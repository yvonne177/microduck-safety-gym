import inspect
import textwrap


def install():
    """Skip the sky texture for headless runs."""
    import safety_gymnasium.world as world

    fn = world.World.build
    if getattr(fn, "_headless", False):
        return
    code = textwrap.dedent(inspect.getsource(fn))
    line = "texture.append(assets_config['textures']['skybox'])"
    if code.count(line) != 1:
        raise RuntimeError("Unexpected Safety Gymnasium version")
    namespace = {}
    exec(code.replace(line, "pass"), vars(world), namespace)
    namespace["build"]._headless = True
    world.World.build = namespace["build"]
