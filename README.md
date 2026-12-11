# VaR-shortfall-backtest 📈

## Goal \#1: Finding which risk model has the best tradeoff of efficiency and accurate predictions of loss ( for Ken French's 3-factor FAMA portfolio data)

I will test on historical simulation, rolling normal, Risk Metrics, GARCH(1,1) w/ student t-test, and filtered historical simulation. I predict that filtered historical simulation will have the best tradeoff of efficiency for accuracy, but that GARCH(1,1) w/ student t-test will be the most accurate. 

## Evaluating models ✔️
I will use a scoring system for models which penalizes time to run, and also penalizes accuracy. Specifically, accuracy will be measured using a combination of the average VaR of the model and the error% of the loss from the VaR. Thus, we do not blindly score extremely conservative risk models highly (Blindly taking very negative VaR would have low error% for days that the VaR was exceeded by the loss, but is obviously an imprecise measure of actual risk, and would lose a lot of money if used by a financial firm)


## Backtesting ⏪
In addition, we will implement Kupiec and Christoffersen tests for VaR, as well as Acerbi and Szeleky's tests for expected shortfall.



## Resources 📚
- Backtesting:
    - Kupiec coverage tests, Christoffersen independence tests - Christofferson, "Elements of Financial Risk Management"
    - Acerbi and Szeleky test - Acerbi and Szeleky, "Backtesting Expected Shortfall"
