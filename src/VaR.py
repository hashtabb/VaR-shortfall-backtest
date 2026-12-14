import numpy as np
from scipy.stats import t # imports t_test
from scipy.stats import norm
import math


#NOTE: for most VaR, stuff is pretty simple 
#         - e.g. just need access to volatilies and returns
#         - if we are assuming that returns R_t follow a distribution, like R_t = sigma_t * z_t (sigma_t is volatility at time t)
#         - then it follows that the p'th quantil  VaR_{t} must just be = -sigma_t * \Phi^{-1}_z(p), where \Phi_z^{-1} is the inverse CDF of z

# The only VaR's that *do not* follow this recipe are HS VaR and FHS VaR
def compute_HS_VaR(loss_array, p, N):
    '''
        loss_array: a pd.Series of losses (-1 * array of returns)
        p: desired p'th quantile to use for VaR
        N: N previous days to use for the historical sampling

        Returns: array of N-day p-quantile HS VaR's
    '''
    Var_series = -1 * loss_array.rolling(window=N).quantile(p, interpolation = 'linear').dropna()
    return Var_series
    

def compute_norm_VaR(vol_array, p): # Note - this requires us having access to a volatillity
    '''
        vol_array: pd.Series of computed daily volatilies (e.g. using GARCH)
        p: desired p'th quantile to use for VaR

        Returns: pd.Series of daily VaR's
    '''
    Var_series = -1 * norm.ppf(p) * vol_array
    return Var_series

def compute_t_VaR(vol_array, p, df):
    Var_series = -1 * t.ppf(p) * vol_array
    return Var_series

def compute_FHS(loss_array, vol_array, p):
    pass # still need to implement this one...

