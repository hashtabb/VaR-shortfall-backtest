import numpy as np
from scipy.stats import t # imports t_test
from scipy.stats import norm
import math

# OK so to be clear... what do we need to do ?


def acerbi_szekely_z2_normal(loss_array, VaR_array, vol_array, p): # this will use a NORMAL model for losses
    '''
        loss_array : array of daily losses (negative returns)
        VaR_array : array of computed daily VaR's
        vol_array : array of volatilities 
            (Here we are assuming R_t = vol_t * z_t, where vol_t is volatility at day t, and z_t is a standard normal)
        p : the same p we use for the previously computed VaR
    '''
    loss_days = (loss_array > VaR_array)
    T = len(loss_array)
    weighted_loss_days = loss_days.astype(int) * loss_array  / ( T * p)

    # now we just need to compute expected shortfall
    # since this comes from a normal distribution, this has an explicit form given by the following:
    # ES_t = (vol_t / p) * phi(   Phi^{-1}(p)  ) --> where
    #     - vol_t = volatility at day t
    #     - p = same probability used in VaR
    #     - phi = pdf of std normal
    #     - Phi^{-1} = inverse of CDF of std normal

    ES_array = vol_array * (norm.pdf(norm.ppf(p)) / p )

    if (ES_array == 0).sum() > 0:
        print('Something went wrong - value from ES was 0 - cannot happen')
        return None
    
    z2 = 1 - (weighted_loss_days / ES_array).sum()
    return z2



# NOTE: ^ HERE we used explicitly that the VaR takes a very specific form when assuming shocks are normal - worth keeping in mind
#         that this computation for ES is not necessarily the most generally applicable




def acerbi_szekely_z2_t(loss_array, VaR_array, vol_array, df, p): # This will use a normalized student-t distribution, with df = degrees of freedom
    '''
        loss_array : array of daily losses (negative returns)
        VaR_array : array of computed daily VaR's
        vol_array : array of volatilities 
            (Here we are assuming R_t = vol_t * z_t, where vol_t is volatility at day t, and z_t is a standardized student-t)
        df: degrees of freedom to use for student-t distribution
        p : the same p we use for the previously computed VaR
    '''
    loss_days = (loss_array > VaR_array)
    T = len(loss_array)
    weighted_loss_days = loss_days.astype(int) * loss_array  / ( T * p)

    # now we just need to compute expected shortfall
    # since this comes from a student-t distribution, this will be more complicated
    # we won't write the formula here, but one can find this equation in Ch.6 of Christoffersen's Elements of risk management, for example


    Cd = math.gamma((df + 1)/2) / ( math.gamma(df / 2) * math.sqrt(math.pi * (df - 2)))
    mult_factor = (Cd / p) * ((df - 2) / (1 - df))
    inner_factor = 1 + (1 / (df - 2)) * t.ppf(p)
    ES_first = mult_factor * math.pow(inner_factor, (1 - df) / 2)

    ES_array = -vol_array * ES_first

    if (ES_array == 0).sum() > 0:
        print('Something went wrong - value from ES was 0 - cannot happen')
        return None
    
    z2 = 1 - (weighted_loss_days / ES_array).sum()
    return z2



    