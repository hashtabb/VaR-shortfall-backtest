import numpy as np
from scipy.special import xlogy

# Can use these if we ALREADY KNOW what the relevant statistics from our data are

# NOTE: both of these test statistics (in the null world) are chi^2 with one degree of freedom
#       so it is relatively easy to test their significance by using a look-up table for the distribution



def ll(k, n, q):                      # log-likelihood of k successes in n trials, given probability q
    '''
        k: number of successes
        n: number of trials
        q: probability of success

        Returns: log likelihood of our observed outcome
    '''
    return xlogy(k, q) + xlogy(n - k, 1 - q)


def kupiec_test(x, T, p):
    '''
        p: theoretical probability of error (used in the context of probability that losses will exceed the VaR)
        T: number of trials
        x: number of errors

        Returns: Kupiec test statistic
        NOTE: this will be distributed like chi^2 with one degree of freedom (so for alpha = 0.05, test if LR > 3.814 )
    '''
    LR = -2 * np.log( (  ( (1 - p) ** (T - x) ) *  ( p ** x))) + 2 * np.log( ((1 - (x/T) ) ** (T - x) ) * ( (x / T) ** x ) )
    return LR

def christoffersen_test(p, n00, n10, n11, n01):

    '''
        p: theoretical probability of error (used in the context of probability that losses will exceed the VaR)
        n00: number of occurrences in our data where a 0 is followed by a 0
        n10: -
        n11: -
        n01: -

        Returns: christoffersen test statistic - (but just the test statistic for independence)
        NOTE: this will be distributed like chi^2 with one degree of freedom (so for alpha = 0.05, test if LR_ind > 3.814 )
    '''
    if (n00 + n01 == 0) or (n10 + n11 == 0):
        print('Issue: one of the classes was never observed')
        return None
    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11)

    ll_markov = ll(n01, n00+n01, p01) + ll(n11, n10+n11, p11)
    ll_iid    = ll(n01+n11, n00+n01+n10+n11, p)
    LR_ind    = -2*(ll_iid - ll_markov)
    return LR_ind


# Can use methods below if we DO NOT KNOW the relevant statistics of our data (e.g. x, T, n00, ... etc.)

def compute_kupiec_stats(loss_array, VaR_array):
    '''
        loss_array: numpy 1-dim array of losses (negative returns) indexed by date
        VaR_array: numpy 1-dim array of VaR index by date (with shared index as VaR)

        Returns: tuple (x, T) --> x = num of exceptions, T = total timeframe
        NOTE: if we are using N-day VaR, then T is NOT equal to N - T is the total number of VaR's we calculate
    '''
    x = (loss_array > VaR_array).sum()
    T = len(loss_array)
    return (x, T)

def compute_christoff_stats(loss_array, VaR_array):
    '''
        loss_array: numpy 1-dim array of losses (negative returns) indexed by date
        VaR_array: numpy 1-dim array of VaR index by date (with shared index as VaR)

        Returns tuple (n00, n01, n10, n11)
    '''
    exceptions = (loss_array > VaR_array)
    shifted_exceptions = exceptions[1:]
    exceptions = exceptions[:-1] 

    # Now at index 0 of both shifted and exceptions, we will have the pairing (today is exception, tomorrow is exception)

    n00 = ((exceptions == 0) & (shifted_exceptions == 0)).sum()
    n10 = ((exceptions == 1) & (shifted_exceptions == 0)).sum()
    n01 = ((exceptions == 0) & (shifted_exceptions == 1)).sum()
    n11 = ((exceptions == 1) & (shifted_exceptions == 1)).sum()

    return (n00, n01, n10, n11)




