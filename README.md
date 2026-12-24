# Solar Power Forecasting System

A machine learning project that estimates the AC power output of a solar plant inverter from the hour, day and month. It compares three regression models and includes a small Flask web app for trying predictions.

This is a learning project. Please read [Limitations](#limitations) before using the results.

## Features

- Cleans the plant data and creates time features
- Trains Decision Tree, K-Nearest Neighbors (KNN) and Random Forest models
- Tests the models with a random split and with a time-based split
- Gives a prediction in the browser from an hour, day and month

## Dataset

`data/solar_data.csv` has 68,778 readings from 22 inverters at one solar plant, taken every 15 minutes from 15 May 2020 to 17 June 2020.

- **Inputs:** `hour`, `day`, `month`, `is_day` (1 from 6:00 to 18:59, otherwise 0)
- **Target:** `AC_POWER` for one inverter

DC power and yield columns are not used as inputs. Rows where AC power is zero (mostly night) are removed before training.

## Results

**Random 80/20 split**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Decision Tree | 143.82 | 190.28 | 0.736 |
| KNN | 103.42 | 150.41 | 0.835 |
| **Random Forest** | **99.61** | **136.22** | **0.864** |
| Hourly average (baseline) | 143.49 | 187.40 | 0.743 |

**Time-based split** (train on earlier days, test on the last 7 days)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Decision Tree | 148.16 | 197.58 | 0.665 |
| KNN | 202.52 | 284.15 | 0.307 |
| Random Forest | 146.67 | 195.78 | 0.671 |
| **Hourly average (baseline)** | **144.41** | **191.34** | **0.686** |

The random split gives higher scores because readings from the same day and hour are in both the training and test data. The time-based split is closer to real forecasting. There, the models do not beat a simple hourly average yet.

You can get these numbers again with `python src/evaluate.py`.

## Project structure

```
├── data/
│   └── solar_data.csv
├── src/
│   ├── data_preprocessing.py   # data cleaning
│   ├── decisionTree.py         # trains the Decision Tree
│   ├── knn.py                  # trains KNN
│   ├── model_training.py       # trains the Random Forest
│   └── evaluate.py             # compares all models
├── templates/
│   └── index.html
├── app.py                      # Flask web app
├── model.pkl                   # Random Forest used by the app
├── decision_tree_model.pkl
├── knn_model.pkl
└── requirements.txt
```

## Setup

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aditya4210/SolarPower-Forecasting-System-ML.git
cd SolarPower-Forecasting-System-ML
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux or macOS
```

Install the packages and start the app:

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000 in your browser.

Run all scripts from the project root, for example `python src/model_training.py`.

## Limitations

- The data covers only about one month from one plant, so predictions for other months or plants are not reliable.
- The models do not use weather data such as sunlight or temperature.
- Night readings are not in the training data, so the app can show a small power value at night when it should be zero.
- The app runs in Flask debug mode, so use it only on your own computer.

## Future work

- Add sunlight and temperature data
- Add recent power readings as inputs
- Return zero for night hours
- Test on more months and more plants

## License

The code is under the [MIT License](LICENSE). The license does not cover the dataset, which belongs to its original publisher.

## Author

Aditya Kumar Pal, M.Tech Computer Science and Engineering
[github.com/Aditya4210](https://github.com/Aditya4210)
