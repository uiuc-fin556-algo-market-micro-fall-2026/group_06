# Machine Learning Trading Strategy for Technology Stocks

**FIN 556 — Group 06, December 2026**  
Bingqi Que, Shreya Sharma, Zilin Mao

## Project overview

For our FIN 556 project, we built a trading strategy that uses machine learning to identify buying opportunities in technology stocks. We wanted to see whether looking at factors such as recent returns, volatility, volume and price movements could help us decide when to enter and exit a trade.

Our project has three main parts: preparing the stock data and selecting useful factors, backtesting trading strategies using four different models, and building an interactive dashboard to compare their performance. We also tested different exit settings to see whether changing the profit target, stop loss or holding period improved the results.

## Data and models

We started with 45 stocks across five sectors: technology, consumer, energy, utilities and finance. The dataset contained 124,470 daily observations between January 2015 and December 2025. For the trading strategy, we focused on nine technology stocks: AAPL, MSFT, NVDA, AMD, ADBE, AVGO, ORCL, CRM and AMAT.

We created 40 features and kept 31 stock-level features after removing nine market- and peer-related inputs. These cover returns and reversal, price trends, intraday and overnight movements, volatility, volume, liquidity and size. Our target was the percentage return over the next ten trading sessions.

To avoid using future information in our trading signals, we trained the models on 2015–2021 data, used 2022–2023 to select exit settings, and evaluated the strategies from January 2, 2024 to December 16, 2025. The training process used walk-forward folds, removed forward-return labels that crossed the training cutoff, and fitted standardization only on each training fold.

We worked with four models: Elastic Net, CatBoost, LightGBM and XGBoost. Elastic Net uses a regularized linear model, while the other three use boosted decision trees to capture more complex relationships. Each produced six selected factors, along with their favorable directions and weights.

XGBoost is a good example of the factors our models selected. Its close-location and signed dollar-volume balance factors each received a weight of 17.7%, followed by the 10-day and 20-day moving-average deviations (17.4% and 16.3%), 20-day breakout position (15.7%) and overnight gap (15.2%). All six favored lower values. For example, a stock trading below its recent moving average could receive a favorable score. This suggests that the profile identifies potential reversals rather than simply following stocks that are already rising.

## How the trading strategy works

Each stock is evaluated using the six factors selected by a model. A factor votes in favor when its favorable percentile reaches 80% of the stock's training history. If at least five of the six agree, the stock qualifies for a trade.

We rank qualifying stocks by weighted factor strength and hold a maximum of three long positions, leaving unused capital in cash. Signals are generated after the market closes, with entry at the next available opening price, subject to a gap limit of 2.5% (3% for LightGBM).

The original exit settings were:

- Maximum holding period: 15 trading sessions.
- Profit target: 2.5 times the mean positive ten-day return on qualifying training signals.
- Stop loss: 0.7 times that same return.

If both the target and stop are touched on the same day, the backtest assumes the stop is reached first because daily prices do not tell us the actual sequence.

For example, the XGBoost strategy purchased 449 shares of NVDA on April 22, 2024, at a split-adjusted price of $78.104. It set a target of $91.163 and a stop of $74.447. The position was closed on May 6, after 11 trading sessions, with a profit of $5,863.59 before costs.

We started each strategy with $100,000. Our benchmark invested the same amount equally across the nine technology stocks and held the initial shares without rebalancing.

## Backtest results

![Weekly portfolio values from the original backtest](report_figures/01_equity_curves.png)

*Figure 1. Account value for each strategy during the 2024–2025 test period, before transaction costs and excluding dividends.*

| Strategy | Total return | Max. drawdown | Sharpe ratio |
| --- | ---: | ---: | ---: |
| CatBoost | 44.87% | -15.98% | 1.057 |
| Elastic Net | 46.44% | -19.18% | 0.992 |
| LightGBM | 59.46% | -29.23% | 1.027 |
| XGBoost | 56.32% | -20.19% | 1.161 |
| Buy and hold | 79.91% | -30.79% | 1.102 |

All four strategies made a profit, but buy-and-hold produced the highest return, finishing with approximately $179,910. LightGBM performed best among the models in terms of total return, while XGBoost had the highest Sharpe ratio. Sharpe measures return relative to volatility; our calculation uses 252 trading sessions per year and a zero risk-free rate.

![Total return versus maximum drawdown](report_figures/02_return_drawdown.png)

*Figure 2. Original strategy returns versus maximum drawdown. A smaller drawdown magnitude indicates a smaller peak-to-trough loss.*

CatBoost had the smallest drawdown at 15.98%, compared with 30.79% for buy-and-hold. XGBoost offered a stronger risk-adjusted return, despite making less money than the benchmark. One reason for the performance difference is that buy-and-hold remains invested in all nine stocks, while our strategies hold fewer stocks and sometimes remain in cash. This can reduce exposure to losses but also cause the strategies to miss gains.

## Testing different exit settings

We then tested whether changing the exit rules could improve the original strategies. We tried five holding periods (5, 10, 15, 20 and 30 sessions), five profit-target multipliers (1.5, 2, 2.5, 3 and 4) and four stop-loss multipliers (0.5, 0.7, 1 and 1.5). Both multipliers were based on the mean positive ten-day return on qualifying training signals. This gave us 100 combinations per model. We kept the factor profiles fixed and chose the configuration with the highest validation Sharpe ratio, requiring at least 20 closed trades.

| Model | Hold (sessions) | Target | Stop | Validation Sharpe |
| --- | ---: | ---: | ---: | ---: |
| CatBoost | 15 | 3.0× | 1.5× | 1.749 |
| Elastic Net | 15 | 4.0× | 1.5× | 1.203 |
| LightGBM | 15 | 2.5× | 0.5× | 1.398 |
| XGBoost | 15 | 4.0× | 1.5× | 1.744 |

All four models kept the 15-session holding period, but each changed its target or stop. We then ran the original and validation-selected rules on the test period, charging the same fee of one basis point (0.01%) on every buy and sell.

![Comparison of original and selected exit settings](report_figures/03_exit_comparison.png)

*Figure 3. Test returns for the original and validation-selected exits, with equal transaction costs.*

| Model | Original return | Selected return | Change (pp) |
| --- | ---: | ---: | ---: |
| CatBoost | 40.62% | 31.42% | -9.21 |
| Elastic Net | 43.59% | 38.60% | -4.99 |
| LightGBM | 56.92% | 43.82% | -13.11 |
| XGBoost | 48.66% | 46.30% | -2.37 |

Changes are calculated using unrounded returns.

The new settings did not improve test returns for any model, even though they performed well during validation. For XGBoost, the selected settings did reduce the maximum drawdown from 20.26% to 17.81%, but the Sharpe ratio fell from 1.04 to 0.94 and the number of trades decreased from 109 to 77.

We also found that transaction costs can affect which trades the strategy is able to place. For the original CatBoost setup, adding a one-basis-point trading fee reduced returns from 44.87% to 40.62% and changed the number of trades from 85 to 84. A fee reduces available cash, which can change whether a later position is affordable. This is why we reran the strategy with costs instead of just subtracting fees from its final profit.

## Dashboard

Our dashboard brings the different parts of the project together. It reads previously saved model results and factor profiles, displays account values and performance metrics, and lets users compare the original trading strategy with different exit configurations. The dashboard replays the strategy rather than retraining the models each time it opens.

![XGBoost strategy comparison in the dashboard](report_figures/04_xgboost_dashboard.png)

*Figure 4. The XGBoost dashboard showing the account values, total returns, drawdowns, Sharpe ratios and trade counts for the two exit configurations.*

Users can also inspect the parameter settings, view data and notebook source hashes, and download experiment settings and results. The data, pipeline and dashboard code are organized in our Group 06 GitHub repository (linked in the references).

## Conclusion

Through this project, we built a working pipeline that takes historical stock data, uses machine learning to select factors, turns those factors into trades and displays the results in an interactive dashboard.

Buy-and-hold achieved the highest total return of 79.91%. Among the models, LightGBM delivered the highest total return (59.46%), XGBoost had the highest Sharpe ratio (1.161), and CatBoost had the smallest drawdown (15.98%). Our attempt to improve the exit settings on validation data did not increase returns on the later test period.

The main takeaway for us was that building a trading strategy involves more than finding a model with good predictions. Entry and exit rules, trading costs and portfolio exposure all affect the final performance. Comparing these results with a straightforward benchmark helped us understand what each strategy actually contributed.

## References

- FIN 556 Group 06 (2026). [Project code, notebooks and dashboard](https://github.com/uiuc-fin556-algo-market-micro-fall-2026/group_06). GitHub repository.
- FIN 556 Group 06 (2026). Machine Learning for Equity Trading: Evidence from Nine Technology Stocks. Final project presentation and dashboard demonstration.
- Zou, H., and Hastie, T. (2005). [Regularization and Variable Selection via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). Journal of the Royal Statistical Society: Series B, 67(2), 301–320.
- Prokhorenkova, L., et al. (2018). [CatBoost: Unbiased Boosting with Categorical Features](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html). Advances in Neural Information Processing Systems, 31.
- Ke, G., et al. (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). Advances in Neural Information Processing Systems, 30.
- Chen, T., and Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785). Proceedings of ACM SIGKDD, 785–794.
