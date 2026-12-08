# Register Algorithms here.
from .bc import BehaviorCloning
from .cpl import CPL, CreditAssignmentCPL, DemoCPL, EstopHoldCPL
from .cpl_kl import CPL_KL
from .cum_estop_cpl import DiscountedCorrCPL
from .ipl_iql import MixedIPL
from .mixed_cpl import MixedCPL
from .piql import PIQL, CreditAssignmentPIQL, DemoPIQL, EstopHoldPIQL, MixedPIQL
from .pm_cpl import PointMassCPL, PointMassCreditAssignmentCPL, PointMassDemoCPL
from .reward_cpl import RewardCPL, RewardCreditCPL, RewardEstopHoldCPL
from .sac import SAC
