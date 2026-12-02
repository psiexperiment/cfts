import importlib.resources


def load_app_icon(name='main-icon'):
    '''
    Load one of the icons in cfts/icons as an Enaml `Icon` for window
    branding.

    Parameters
    ----------
    name : str
        The icon's file name without ``.png``: ``'main-icon'`` for the
        launcher, ``'inspector-icon'`` for the stimulus inspector.

    Uses `importlib.resources` rather than a `__file__`-relative path so
    this keeps working if cfts is ever installed as a zipped wheel.
    '''
    from enaml.icon import Icon, IconImage
    from enaml.image import Image

    data = importlib.resources.files('cfts').joinpath(
        'icons', f'{name}.png').read_bytes()
    return Icon(images=[IconImage(image=Image(data=data, format='png'))])
