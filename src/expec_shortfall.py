import numpy as np
from scipy.stats import t # imports t_test
from scipy.stats import norm
import math

#All of these are for one-day expected shortfall, and will rely on the analytical formulation
#  which is possible by ASSUMING our returns follow form R_t = sigma_t z_t, where z_t is some KNOWN distribution (normal, student-t, gumbel, etc.)

def sample_conditional_expec(window, p):  #will compute the sample mean of the values in the series which fall BELOW the pth quantile
    '''
        Returns: E[x  | x < pth quantile]
    '''
    VaR = window.quantile(p, interpolation = 'linear')
    low_vals = window[window < VaR]
    return low_vals.mean()

def compute_HS_ES(loss_series, p, N):
    '''
        loss_array: a pd.Series of losses (-1 * array of returns)
        p: desired p'th quantile to use for VaR
        N: N previous days to use for the historical sampling

        Returns: pandas series of N-day p-quantile historically sampled expected shortall
    '''

    ES_series = loss_series.rolling(window=N).apply(lambda x: sample_conditional_expec(x, p)).dropna()
    return ES_series    

def compute_norm_ES(vol_array, p): #note - this requires us having access to computed volatilities, e.g. from RiskMetrics, GARCH, etc)
    '''
        vol_array: pd.series of daily volatilities
        p: desired p'th quantile to use for ES

        Returns: pd.series of expected shortfall for days in the index of vol_array
    '''
    # since this comes from a normal distribution, this has an explicit form given by the following:
    # ES_t = (vol_t / p) * phi(   Phi^{-1}(p)  ) --> where
    #     - vol_t = volatility at day t
    #     - p = same probability used in VaR
    #     - phi = pdf of std normal
    #     - Phi^{-1} = inverse of CDF of std normal

    ES_array = (-1)* vol_array * (norm.pdf(norm.ppf(p)) / p )
    return ES_array

def compute_t_ES(vol_array, p, df):
    '''
        vol_array: pd.series of daily volatilities
        p: desired p'th quantile to use for ES
        df: desired degrees of freedom to use in normalized t-distribution

        Returns: pd.series of expected shortfall for days in the index of vol_array
    '''

    Cd = math.gamma((df + 1)/2) / ( math.gamma(df / 2) * math.sqrt(math.pi * (df - 2)))
    mult_factor = (Cd / p) * ((df - 2) / (1 - df))
    inner_factor = 1 + (1 / (df - 2)) * t.ppf(p)
    ES_first = mult_factor * math.pow(inner_factor, (1 - df) / 2)

    ES_array = vol_array * ES_first
    return ES_array
    
