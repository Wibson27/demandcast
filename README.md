# demandcast

demandcast forecasts daily demand for a grocery chain, 15 days ahead, so that each store orders the right amount of stock. Order too much and perishables expire on the shelf; order too little and customers find empty shelves. The project ends where a real engagement would end: not at a model score, but at an ordering policy priced in money, including one scenario whose correct answer is "keep it simple".

The data is real: [Corporacion Favorita](https://www.kaggle.com/competitions/store-sales-time-series-forecasting), a large Ecuadorian grocery retailer. 54 stores, 33 product families, every day from January 2013 to August 2017, about 3 million rows, plus context tables for stores, oil prices, holidays and transactions. The window contains a magnitude 7.8 earthquake, which gets its own notebook.

## The results

| forecaster | mean WAPE over 4 held-out windows |
|---|---|
| Seasonal naive (same weekday, 3 weeks back) | 0.192 |
| Same-weekday mean of the last 4 weeks | 0.153 |
| **LightGBM** | **0.123** |

WAPE is total absolute error divided by total actual sales: 0.123 means the forecasts are off by about 12 units for every 100 actually sold. The model wins in all four validation windows with bias near zero everywhere, and the perishables the product exists for are its best families: PRODUCE at 0.090, DAIRY at 0.103, staple groceries at 0.108.

![Backtest](reports/figures/backtest_wape.png)

## What the analysis found

1. The evaluation protocol (15-day horizon, four frozen validation windows, WAPE plus bias) was fixed in notebook 01, before any model existed. Deciding how to measure after seeing results is how forecasts get oversold.
2. The grid contains two kinds of zero. Eight stores opened mid-history, and their pre-opening rows (7.4% of the data) are structural zeros that were masked everywhere, because 222,000 free perfect predictions flatter every metric.
3. The weekly cycle is a factor of 1.6 (Sunday 1.29x, Thursday 0.79x), and the payday effect is real but lives at month-end, not the 15th: the first three days of a month run 12 to 17 percent above average.
4. Holidays do not lift sales on the day itself (flat, minus 0.4%). The run-up is the event: December 23 is the biggest repeating day of the year at 1.70x. All fifteen record days in the data decompose into known causes, including one election eve under an alcohol ban.
5. The famous oil story died honestly. Ecuador is an oil economy and the raw correlation looks impressive, but it is two trends passing each other: month-over-month changes correlate at 0.014. The model later confirmed the verdict by giving oil 0.9% of its attention.
6. The earthquake flipped an intuition. The demand surge did not happen at the epicenter: Manabi's stores collapsed to 0.18x normal and stayed depressed for weeks, while Quito, 170 km away and undamaged, ran at 2.18x, and the rest of the country stayed flat. The emergency basket is measured (electronics 1.94x, personal care 1.84x, staples 1.79x, water 1.51x, alcohol down 18% under restrictions), the acute surge lasted six days, and none of it was paid back by a later dip.
7. The model self-heals from shocks through its rolling-mean features, but only after its 16-day lag window catches up. For the first two weeks after the next disaster, the model is blind, and the notebook 03 playbook is the human override.
8. The point forecast is not automatically the right order quantity. Under balanced costs it is (an honest "you do not need more machinery"), but when stockouts cost more than waste, ordering at a calibrated 70th percentile beats the point forecast by about 15% of total cost. The service level is a business number, and the quantile ladder lets the business choose it.

![Earthquake regions](reports/figures/quake_regions.png)

![Newsvendor curves](reports/figures/newsvendor_curves.png)

## The notebooks

Each follows the same pattern: ask a question, show the evidence, make a decision. All executed with outputs saved.

| notebook | what it decides |
|---|---|
| [01 - audit and protocol](notebooks/01_audit_and_protocol.ipynb) | the two kinds of zero, the missing Christmases, and the evaluation protocol frozen before any model |
| [02 - demand drivers](notebooks/02_demand_drivers.ipynb) | six claims tested: two cycles confirmed and reshaped, holidays corrected, promotions kept honest, oil killed |
| [03 - the earthquake](notebooks/03_earthquake.ipynb) | the event study that flips the disaster-demand intuition, and the client-facing playbook |
| [04 - model and backtest](notebooks/04_model_backtest.ipynb) | horizon-safe features, the honest naive, LightGBM over four frozen folds, two probations closed |
| [05 - forecast to money](notebooks/05_forecast_to_money.ipynb) | calibrated quantile ladder, and the newsvendor simulation where the right policy depends on the cost world |

## Run it

```bash
git clone <this repo> && cd demandcast
pip install -r requirements.txt
```

The data comes from a public mirror on Hugging Face (no account needed):

```bash
python -c "
import urllib.request
base = 'https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting/resolve/main'
for f in ['train.csv','test.csv','oil.csv','holidays_events.csv','stores.csv','transactions.csv']:
    urllib.request.urlretrieve(f'{base}/{f}', f'data/raw/{f}')
    print(f)"

# build the processed tables
cd src
python -m demandcast.data
python -m demandcast.features
cd ..

# then run notebooks 01-05 in order (jupyter lab)
```

## Structure

```
demandcast/
├── data/                      # not committed; rebuilt by the commands above
├── notebooks/                 # 01 to 05, the full analysis, executed
├── reports/figures/           # charts used in this README
└── src/demandcast/
    ├── data.py                # loading, the frozen protocol, WAPE and bias
    └── features.py            # horizon-safe features (lags start at 16 days)
```

## Limitations, stated plainly

- The four validation windows all sit in summer 2017. The model was never tested across a December, and Christmas is the hardest fortnight of the year; a production rollout would backtest across one before trusting it there.
- The grain is store x family. Real ordering happens at store x item, one level deeper, where series are sparser and errors larger. The findings transfer as method, not as numbers.
- The newsvendor costs are stated, stylized inputs. The two-scenario structure is the point: the policy conclusion moves with the cost ratio, so the ratio must come from the business, not from this repo.
- The earthquake analysis measures one event at one retailer. It is a case study with clean numbers, not a general law of disaster demand.
- Sales mix units and kilograms across families, so unit totals across families are not meaningful business quantities and are never used as such.

Data: Corporacion Favorita via the [Kaggle competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting), mirrored publicly [on Hugging Face](https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting).
