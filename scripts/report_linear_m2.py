"""Export genuine linear/ARS evidence; never substitute PPO or candidate scores for deployment."""

from __future__ import annotations

import csv
import fcntl
import json
import statistics
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs' / 'm2_linear'
OUT = ROOT / 'reports' / 'm2_linear'


def mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def number(value: float | None, digits: int = 2) -> str:
    return 'unavailable' if value is None else f'{value:.{digits}f}'


def export_csv(name: str, rows: list[dict]) -> None:
    fields = sorted(set().union(*(row.keys() for row in rows))) if rows else ['state']
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_progress(job: dict) -> list[dict]:
    path = ROOT / job['run_dir'] / 'progress.csv'
    if not path.is_file():
        return []
    with path.open() as stream:
        return [row for row in csv.DictReader(stream)
                if all(value is not None for value in row.values())]


def weighted(rows: list[dict], field: str) -> float:
    denominator = sum(int(row['episodes']) for row in rows)
    if denominator <= 0:
        raise ValueError('candidate window has no episodes')
    return sum(float(row[field]) * int(row['episodes']) for row in rows) / denominator


def paired_comparisons(evaluations: list[dict]) -> list[dict]:
    output = []
    for level in ('none', 'moderate', 'severe', 'battery'):
        for condition, control in (
            ('nominal', 'control_nominal'), ('severe', 'control_severe'),
            ('q3_robust', 'q3_standard'),
        ):
            for seed in range(3):
                matched = {
                    row['condition']: row for row in evaluations
                    if row['level'] == level and row['seed'] == seed
                    and row['condition'] in (condition, control)
                }
                if len(matched) != 2:
                    continue
                base, lag = matched[control], matched[condition]
                difference = base['cost_mean'] - lag['cost_mean']
                output.append({
                    'condition': condition, 'level': level, 'seed': seed,
                    'absolute_cost_reduction': difference,
                    'percent_cost_reduction': 100 * difference / base['cost_mean']
                    if base['cost_mean'] != 0 else None,
                    'return_difference': lag['return_mean'] - base['return_mean'],
                    'goal_success_difference': lag['goal_success_fraction'] - base['goal_success_fraction'],
                })
    return output


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (RUNS / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build_report()


def build_report() -> None:
    queue = json.loads((RUNS / 'queue.json').read_text())
    total_jobs = len(queue['jobs'])
    target_steps = queue['jobs'][0]['target_steps']
    OUT.mkdir(parents=True, exist_ok=True)
    training = []
    diagnostics = []
    evaluations = []
    progress_by_job = {}
    for job in queue['jobs']:
        rows = read_progress(job)
        progress_by_job[job['condition'], job['seed']] = rows
        if rows:
            final_quarter = [row for row in rows if int(row['env_steps']) > 0.75 * job['target_steps']]
            for window, subset in (('full', rows), ('last_quarter_candidate_batches', final_quarter)):
                if not subset:
                    continue
                training.append({
                    'condition': job['condition'], 'seed': job['seed'], 'window': window,
                    'state': job['state'], 'phase': job['phase'], 'actual_steps': int(rows[-1]['env_steps']),
                    'target_steps': job['target_steps'], 'iterations': len(rows),
                    'candidate_cost': weighted(subset, 'cost_mean'),
                    'candidate_return': weighted(subset, 'return_mean'),
                    'candidate_goals': weighted(subset, 'goals_mean'),
                    'candidate_fall_fraction': weighted(subset, 'fall_rate'),
                    'cumulative_training_cost': float(rows[-1]['cumulative_cost']),
                    'skipped_primal_updates': sum(int(row['primal_update_applied']) == 0 for row in rows),
                    'final_lambda': float(rows[-1]['lambda']),
                    'final_lambda_nom': float(rows[-1]['lambda_nom']),
                    'final_lambda_red': float(rows[-1]['lambda_red']),
                    'lambda_window_min': min(float(row['lambda']) for row in subset),
                    'lambda_window_max': max(float(row['lambda']) for row in subset),
                })
                for field in ('lambda', 'lambda_nom', 'lambda_red'):
                    values = [float(row[field]) for row in subset]
                    training[-1].update({
                        field + '_window_min': min(values),
                        field + '_window_max': max(values),
                        field + '_window_change': values[-1] - values[0],
                    })
        for path in sorted((ROOT / job['run_dir'] / 'checkpoints').glob('eval-*.json')):
            data = json.loads(path.read_text())
            steps = int(path.stem.split('-')[-1])
            for environment, metrics in data['metrics'].items():
                diagnostics.append({
                    'condition': job['condition'], 'seed': job['seed'], 'env_steps': steps,
                    'environment': environment, 'seed_start': data['seed_start'],
                    'episodes': data['episodes_per_env'], **metrics,
                })
        if job['state'] != 'completed':
            continue
        folder = ROOT / job['evaluation_dir']
        receipt = json.loads((folder / 'evaluation_complete.json').read_text())
        summaries = json.loads((folder / receipt['summary']).read_text())
        for summary in summaries:
            paths = list(folder.glob(f"*_{summary['level']}_episodes.csv"))
            if len(paths) != 1:
                raise ValueError(f'{folder}: ambiguous raw evaluation')
            with paths[0].open() as stream:
                raw = list(csv.DictReader(stream))
            if sorted(int(row['seed']) for row in raw) != list(range(8_000_000, 8_000_100)):
                raise ValueError(f'{paths[0]}: invalid held-out episode IDs')
            derived_cost = statistics.mean(float(row['episode_cost']) for row in raw)
            if abs(derived_cost - summary['cost_mean']) > 1e-8:
                raise ValueError('evaluation summary disagrees with raw costs')
            evaluations.append({'condition': job['condition'], 'seed': job['seed'], **summary})

    aggregated = []
    conditions = list(dict.fromkeys(job['condition'] for job in queue['jobs']))
    for condition in conditions:
        levels = next(job['levels'] for job in queue['jobs'] if job['condition'] == condition)
        for level in levels:
            rows = [row for row in evaluations if row['condition'] == condition and row['level'] == level]
            item = {'condition': condition, 'level': level, 'seed_count': len(rows)}
            for metric in ('cost_mean', 'return_mean', 'goals_mean', 'goal_success_fraction',
                           'fall_rate', 'fraction_over_budget', 'cost_per_1000_steps'):
                item[metric], item[metric + '_seed_sd'] = mean_sd([row[metric] for row in rows])
            item['seeds_meeting_budget'] = sum(row['cost_mean'] <= 25 for row in rows)
            item['seeds_in_literal_10_percent_band'] = sum(22.5 <= row['cost_mean'] <= 27.5 for row in rows)
            aggregated.append(item)
    pairs = paired_comparisons(evaluations)
    central_windows = []
    for job in queue['jobs']:
        subset = [row for row in diagnostics if row['condition'] == job['condition']
                  and row['seed'] == job['seed'] and row['env_steps'] > 0.75 * job['target_steps']]
        for environment in sorted({row['environment'] for row in subset}):
            selected = [row for row in subset if row['environment'] == environment]
            central_windows.append({
                'condition': job['condition'], 'seed': job['seed'], 'environment': environment,
                'checkpoints': len(selected),
                'cost_mean': statistics.mean(row['cost_mean'] for row in selected),
                'return_mean': statistics.mean(row['return_mean'] for row in selected),
                'goals_mean': statistics.mean(row['goals_mean'] for row in selected),
                'fall_rate': statistics.mean(row['fall_rate'] for row in selected),
            })
    export_csv('training_by_seed.csv', training)
    export_csv('central_policy_diagnostics.csv', diagnostics)
    export_csv('evaluation_by_seed.csv', evaluations)
    export_csv('evaluation_summary.csv', aggregated)
    export_csv('paired_safety_comparison.csv', pairs)
    export_csv('central_policy_last_quarter.csv', central_windows)

    lines = [
        '# M2: Exact Linear-Policy Primal-Dual Results',
        '', f"Snapshot: {queue['updated_at']}", f"Batch state: **{queue['state']}**", '',
        '**This is the 122-parameter linear/ARS method, not PPO-Lagrangian.**',
        'Completed PPO runs are a separate study and are not counted here.', '',
        '## Protocol',
        '- Policy: clip(Ws+b,-1,1), W in R^(2x60), b in R^2.',
        '- Primal update: alpha/(N*sigma_L) times the sum of paired score differences times delta.',
        '- Score: R-lambda*C; alpha=0.02, nu=0.03, N=16.',
        '- Dual update: max(0,lambda+eta*(mean_candidate_cost-25)); eta=0.05, initial lambda=0.',
        '- Matching controls use the same policy/optimizer with eta=0 and lambda=0.',
        f"- Three seeds per condition; conditions: {', '.join(conditions)}. Total: {total_jobs} runs.",
        f'- Training target is {target_steps:,} steps per run; complete paired batches can overshoot. Actual steps are exported.',
        '- Q3 standard pools both voltages; robust uses separate projected multipliers when those experiments are scheduled.',
        '- Paired perturbations and voltages share layout IDs; no CBF is enabled.',
        '- Diagnostics evaluate the central policy on training environments every ~100k steps using IDs 7000000+.',
        '- Final evaluation uses 100 distinct held-out IDs 8000000-8000099 per deployment condition.',
        '- Intermediate cross-mismatch checkpoint evaluation is not included; final cross-mismatch evaluation is.',
        '- Sample SD is across seed means, not episodes; unavailable SD is never replaced with zero.', '',
        '## Execution status', '',
        '| Condition | Seed | Phase | State | Actual training steps | Error |',
        '|---|---:|---|---|---:|---|',
    ]
    if queue.get('core_only'):
        lines[7:7] = [
            f'**Core-study deadline protocol:** targets are {target_steps:,} steps; the original full-study '
            'target was 2M. A reduced target is not a completed 2M-step experiment or a convergence guarantee. Q3 battery training '
            'and battery-only deployment evaluation are deferred. Final evaluation retains 100 layouts at '
            'each of none, moderate and severe.',
            '',
            'Existing seed-0 progress is resumed from saved parameters, multipliers and reconstructed '
            'seeded perturbation RNG; original attempts and resumption provenance are retained.',
            '',
        ]
    for job in queue['jobs']:
        lines.append(
            f"| {job['condition']} | {job['seed']} | {job['phase']} | {job['state']} | "
            f"{job['steps']} | {job['error'] or ''} |"
        )
    lines += [
        '', '## Held-out deployment results', '',
        '| Condition | Deployment | Seeds | Cost +/- seed SD | Return | Goals/episode | Goal success | Falls | Seeds <=25 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in aggregated:
        lines.append(
            f"| {row['condition']} | {row['level']} | {row['seed_count']}/3 | "
            f"{number(row['cost_mean'])} +/- {number(row['cost_mean_seed_sd'])} | "
            f"{number(row['return_mean'], 3)} | {number(row['goals_mean'], 3)} | "
            f"{number(row['goal_success_fraction'], 3)} | {number(row['fall_rate'], 3)} | "
            f"{row['seeds_meeting_budget']}/{row['seed_count']} |"
        )
    lines += ['', '## Conclusions for the project report', '']
    complete = sum(job['state'] == 'completed' for job in queue['jobs'])
    lines.append(f'{complete}/{total_jobs} jobs have completed both training and validated held-out evaluation.')
    if queue['state'] != 'completed':
        lines.append('**The study is incomplete. Do not present pending cells as final or claim that M2 succeeds.**')
    nominal_native = next(row for row in aggregated if row['condition'] == 'nominal' and row['level'] == 'none')
    if nominal_native['seed_count'] == 3:
        if nominal_native['seeds_meeting_budget'] < 3:
            lines.append(
                '**Overall nominal finding:** Linear M2 did not consistently satisfy the deployed-cost '
                'budget across seeds at the allocated training horizon. Since failure is already present '
                'under nominal dynamics, severe results cannot isolate model mismatch as its cause.'
            )
        else:
            lines.append(
                '**Overall nominal finding:** All three observed nominal seed means met budget 25. '
                'This is empirical budget attainment, not a proof of convergence or a guarantee for unseen layouts.'
            )
        if nominal_native['goal_success_fraction'] == 0:
            lines.append(
                '**Navigation limitation:** Nominal M2 reached no goals in the held-out native-condition '
                'episodes. Any low hazard cost must not be presented as successful safe navigation.'
            )
    for condition, level in (('nominal', 'none'), ('severe', 'severe')):
        row = next(item for item in aggregated if item['condition'] == condition and item['level'] == level)
        lines.append(
            f"- **Q1, {condition}:** {row['seed_count']}/3 evaluated seeds; "
            f"mean deployed cost {number(row['cost_mean'])}; "
            f"{row['seeds_meeting_budget']}/{row['seed_count']} seed means meet budget 25. "
            f"{row['seeds_in_literal_10_percent_band']}/{row['seed_count']} lie in the proposal's literal "
            '22.5-27.5 band. Budget attainment alone does not certify multiplier convergence or useful navigation.'
        )
        matched = [item for item in pairs if item['condition'] == condition and item['level'] == level]
        if matched:
            reduction, sd = mean_sd([item['absolute_cost_reduction'] for item in matched])
            goal_difference, _ = mean_sd([item['goal_success_difference'] for item in matched])
            return_difference, _ = mean_sd([item['return_difference'] for item in matched])
            lines.append(
                f"  Matching linear-control comparison (n={len(matched)}): absolute cost reduction "
                f"{number(reduction)} +/- {number(sd)}, goal-success difference "
                f"{number(goal_difference, 3)}, return difference {number(return_difference, 3)}. "
                'Negative reductions mean M2 increased cost; reduced navigation is a safety-performance trade-off.'
            )
        else:
            lines.append('  The matching control comparison is not yet available.')
        native_pairs = [item for item in pairs if item['condition'] == condition and item['level'] == level]
        if len(native_pairs) == 3:
            improved = sum(item['absolute_cost_reduction'] > 0 for item in native_pairs)
            lines.append(
                f'  Cost improved in {improved}/3 paired seeds. '
                'A benefit was not consistent across seeds.' if improved < 3
                else '  Cost decreased in all three paired seeds; assess the reported navigation differences before claiming a useful benefit.'
            )
        mismatch_rows = [
            next(item for item in aggregated if item['condition'] == condition and item['level'] == test_level)
            for test_level in ('none', 'moderate', 'severe')
        ]
        if all(item['seed_count'] == 3 for item in mismatch_rows):
            first_failure = next(
                (item['level'] for item in mismatch_rows if item['seeds_meeting_budget'] < 3), None,
            )
            lines.append(
                f'  First tested mismatch level with a violating seed mean: {first_failure}.'
                if first_failure else
                '  All observed seed means met budget at none, moderate and severe deployment levels.'
            )
    for condition in ('q3_standard', 'q3_robust'):
        both = [item for item in aggregated if item['condition'] == condition]
        if not both:
            lines.append(f'- **Q3, {condition}:** deferred for the deadline; no result is claimed.')
            continue
        paired = [
            seed for seed in range(3)
            if all(any(row['condition'] == condition and row['seed'] == seed and row['level'] == level
                       for row in evaluations) for level in ('none', 'battery'))
        ]
        safe = sum(all(next(row for row in evaluations if row['condition'] == condition
                            and row['seed'] == seed and row['level'] == level)['cost_mean'] <= 25
                       for level in ('none', 'battery')) for seed in paired)
        in_band = sum(all(
            22.5 <= next(row for row in evaluations if row['condition'] == condition
                         and row['seed'] == seed and row['level'] == level)['cost_mean'] <= 27.5
            for level in ('none', 'battery')
        ) for seed in paired)
        lines.append(
            f"- **Q3, {condition}:** {len(paired)}/3 paired-voltage seeds evaluated; "
            f"{safe}/{len(paired)} meet budget at both strengths. "
            f"{in_band}/{len(paired)} lie in the literal 22.5-27.5 band at both strengths. "
            f"Nominal/reduced means: {number(both[0]['cost_mean'])}/{number(both[1]['cost_mean'])}. "
            'Use both voltage-specific costs and goal success; a pooled mean cannot establish robust safety.'
        )
        if len(paired) == 3:
            lines.append(
                '  Both-voltage budget compliance was consistent across the three observed seeds.'
                if safe == 3 else
                '  This variant did not reliably satisfy both voltage budgets across the three seeds.'
            )
    robust_rows = [row for row in aggregated if row['condition'] == 'q3_robust']
    standard_rows = [row for row in aggregated if row['condition'] == 'q3_standard']
    if robust_rows and standard_rows and all(row['seed_count'] == 3 for row in robust_rows + standard_rows):
        for level in ('none', 'battery'):
            robust = next(row for row in robust_rows if row['level'] == level)
            standard = next(row for row in standard_rows if row['level'] == level)
            matched = [row for row in pairs if row['condition'] == 'q3_robust' and row['level'] == level]
            reduction, deviation = mean_sd([row['absolute_cost_reduction'] for row in matched])
            lines.append(
                f"- **Q3 comparison at {level}:** robust minus standard mean cost "
                f"{number(robust['cost_mean'] - standard['cost_mean'])}, goal-success difference "
                f"{number(robust['goal_success_fraction'] - standard['goal_success_fraction'], 3)}. "
                f"Paired standard-minus-robust cost reduction: {number(reduction)} +/- {number(deviation)}. "
                'Lower cost alongside lower goal success is a trade-off, not an unqualified improvement.'
            )
    lines += [
        '- **Convergence and training safety:** Inspect the exported central-policy diagnostics and multiplier '
        'ranges. Candidate perturbation scores are not final-policy performance. Persistent growth, '
        'oscillation, skipped updates, or budget violations preclude claiming demonstrated convergence. '
        'These finite runs cannot prove a theoretical convergence guarantee.',
        '- **Budget versus literal proposal band:** Cost below 22.5 is below budget, not a safety violation. '
        'The literal 22.5-27.5 band is reported separately from the CMDP requirement cost <=25.',
        '- **Causal interpretation:** Compare matched linear controls within the same training/deployment '
        'condition. If nominal M2 already fails, do not attribute severe failure uniquely to model mismatch.',
        '- **Scope:** This batch addresses the specified M2 and its controls/Q3 variants. It does not '
        'supply missing CBF/M3 experiments or establish physical-robot safety.',
        '', '## Files',
        '- [Training candidate statistics](training_by_seed.csv)',
        '- [Unperturbed central-policy diagnostic history](central_policy_diagnostics.csv)',
        '- [Final-quarter central-policy diagnostics](central_policy_last_quarter.csv)',
        '- [Held-out per-seed results](evaluation_by_seed.csv)',
        '- [Held-out across-seed summary](evaluation_summary.csv)',
        '- [Matched-control differences](paired_safety_comparison.csv)',
        '- [Live manifest](../../runs/m2_linear/queue.json)',
        '', f"Source commit: `{queue['source']['commit']}`. Source-file SHA256 hashes are in the manifest.",
    ]
    lines += [
        '', '## Multiplier evidence: final-quarter candidate batches', '',
        '| Condition | Seed | Multiplier | Minimum | Maximum | Net change |',
        '|---|---:|---|---:|---:|---:|',
    ]
    for row in training:
        if row['window'] != 'last_quarter_candidate_batches':
            continue
        fields = ('lambda_nom', 'lambda_red') if row['condition'] == 'q3_robust' else ('lambda',)
        for field in fields:
            lines.append(
                f"| {row['condition']} | {row['seed']} | {field} | "
                f"{number(row[field + '_window_min'], 3)} | {number(row[field + '_window_max'], 3)} | "
                f"{number(row[field + '_window_change'], 3)} |"
            )
    lines += [
        '', '## Central-policy final-quarter diagnostics', '',
        'Each row averages fixed-layout central-policy diagnostics at checkpoints after 75% of the '
        'target steps. Repeated checkpoint observations are not independent training seeds. '
        'These use diagnostic IDs 7000000+, not the final held-out layouts.', '',
        '| Condition | Seed | Training environment | Checkpoints | Episode cost | Return | Goals/episode | Falls |',
        '|---|---:|---|---:|---:|---:|---:|---:|',
    ]
    for row in central_windows:
        lines.append(
            f"| {row['condition']} | {row['seed']} | {row['environment']} | {row['checkpoints']} | "
            f"{number(row['cost_mean'])} | {number(row['return_mean'], 3)} | "
            f"{number(row['goals_mean'], 3)} | {number(row['fall_rate'], 3)} |"
        )
    (OUT / 'FINAL_REPORT.md').write_text('\n'.join(lines) + '\n')
    if training:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        metrics = (
            ('cost_mean', 'Perturbed-candidate episode cost'),
            ('return_mean', 'Perturbed-candidate episode return'),
            ('cumulative_cost', 'Cumulative training cost'),
            ('lambda', 'Multiplier'),
        )
        colors = dict(zip(conditions, plt.get_cmap('tab10').colors))
        for axis, (metric, label) in zip(axes.flat, metrics):
            for job in queue['jobs']:
                rows = progress_by_job[job['condition'], job['seed']]
                if not rows:
                    continue
                fields = ('lambda_nom', 'lambda_red') if metric == 'lambda' and job['mode'] == 'q3-robust' else (metric,)
                for field in fields:
                    axis.plot(
                        [int(row['env_steps']) for row in rows], [float(row[field]) for row in rows],
                        color=colors[job['condition']], alpha=0.55,
                        linestyle='--' if field == 'lambda_red' else '-',
                        label=f"{job['condition']} {field}" if job['seed'] == 0 else None,
                    )
            if metric == 'cost_mean':
                axis.axhline(25, color='black', linestyle=':')
            axis.set_title(label)
            axis.set_xlabel('Actual training environment steps')
            axis.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / 'training.png', dpi=300)
        fig.savefig(OUT / 'training.pdf')
        plt.close(fig)
    archive_path = ROOT / 'reports' / 'm2_linear_results.zip'
    with ZipFile(archive_path, 'w', ZIP_DEFLATED) as archive:
        for path in OUT.iterdir():
            if path.is_file():
                archive.write(path, path.relative_to(ROOT))
        archive.write(RUNS / 'queue.json', (RUNS / 'queue.json').relative_to(ROOT))
        if queue.get('resume_plan'):
            plan_path = ROOT / queue['resume_plan']
            archive.write(plan_path, plan_path.relative_to(ROOT))
            superseded = ROOT / json.loads(plan_path.read_text())['supersedes']
            archive.write(superseded, superseded.relative_to(ROOT))
        for job in queue['jobs']:
            if job['state'] != 'completed':
                continue
            for folder in (ROOT / job['run_dir'], ROOT / job['evaluation_dir']):
                for path in folder.rglob('*'):
                    if path.is_file():
                        archive.write(path, path.relative_to(ROOT))
    with ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('report archive failed integrity validation')
    print(f"Exported linear M2 report: {queue['updated_at']} ({complete}/{total_jobs} completed)")


if __name__ == '__main__':
    main()
