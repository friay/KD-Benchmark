from .base import DistillConfig, Vanilla
from .response import KD, DKD, CTKD, LSKD, RLD, GDKD
from .feature import FitNet, AT, NST, ReviewKD
from .relation import SP, RKD, DIST

GROUPS = {
    'response': {'kd': KD,
                 'dkd': DKD,
                 'ctkd': CTKD,
                 'lskd': LSKD,
                 'rld': RLD,
                 'gdkd': GDKD},

    'feature': {'fitnet': FitNet,
                'at': AT,
                'nst': NST,
                'reviewkd': ReviewKD},

    'relation': {'sp': SP,
                 'rkd': RKD,
                 'dist': DIST},
}
REGISTRY = {name: cls for group in GROUPS.values() for name, cls in group.items()}
METHODS = tuple(REGISTRY)
ADAPTED = {'fitnet', 'ctkd', 'reviewkd'}


def category(method):
    return next((name for name, group in GROUPS.items() if method in group), 'baseline')


def build_distiller(method, student, teacher, config):
    cls = Vanilla if method == 'vanilla' else REGISTRY[method]
    if method != 'vanilla' and teacher is None:
        raise ValueError('A pretrained teacher is required')
    return cls(student, teacher, config)


def defaults(method):
    return DistillConfig(temperature=2.0 if method == 'lskd' else 4.0, alpha=.5)
