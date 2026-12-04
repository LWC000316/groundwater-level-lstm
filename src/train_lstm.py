# -*- coding: utf-8 -*-
"""
Created on Mon Jan 6 14:59:23 2020

@author: 박창희 (주)지오그린21
"""
import numpy as np
from math import sqrt
from pathlib import Path

from matplotlib import pyplot
from pandas import read_csv
from pandas import DataFrame
from pandas import concat
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

#tensorflow 2.0
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.layers import LSTM
 
# convert series to supervised learning
def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
	n_vars = 1 if type(data) is list else data.shape[1]
	df = DataFrame(data)
	cols, names = list(), list()
	# input sequence (t-n, ... t-1)
	for i in range(n_in, 0, -1):
		cols.append(df.shift(i))
		names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]
	# forecast sequence (t, t+1, ... t+n)
	for i in range(0, n_out):
		cols.append(df.shift(-i))
		if i == 0:
			names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
		else:
			names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]
	# put it all together
	agg = concat(cols, axis=1)
	agg.columns = names
	# drop rows with NaN values
	if dropnan:
		agg.dropna(inplace=True)
	return agg
 
# paths (relative to the repository root)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data' / 'processed'
RESULTS_DIR = ROOT / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# load training and testing dataset
dataset = read_csv(DATA_DIR / 'hongcheon4_2021_2022.csv', header=0, index_col=0)
values = dataset.values

# load  input for 7 day prediction
rainFdata = read_csv(DATA_DIR / 'rain_forecast_7d.csv', header=0, index_col=0)
rainFvalues = rainFdata.values

# ensure all data is float
values = values.astype('float32')
rainFvalues = rainFvalues.astype('float32')

# normalize features
scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(values)
rainFvalues = scaler.transform(rainFvalues)

# frame as supervised learning
reframed = series_to_supervised(scaled, 1, 1)

# drop columns we don't want to predict
reframed.drop(reframed.columns[[3]], axis=1, inplace=True)
print(reframed.head())
 
# split into train and test sets
values = reframed.values

#trainSize = int(len(values)* 0.35) or
trainSize = 365
train = values[:trainSize, :]
test = values[trainSize:, :]

# split into input and outputs
train_X, train_y = train[:, :-1], train[:, -1]
test_X, test_y = test[:, :-1], test[:, -1]
act_X = test[-7:,:-1]

# reshape input to be 3D [samples, timesteps, features]
train_X = train_X.reshape((train_X.shape[0], 1, train_X.shape[1]))
test_X = test_X.reshape((test_X.shape[0], 1, test_X.shape[1]))
act_X = act_X.reshape((act_X.shape[0], 1, act_X.shape[1]))

# 7day rain forcast values
act_X[:,0,1] = rainFvalues[:,1]
print(train_X.shape, train_y.shape, test_X.shape, test_y.shape)
 
# design network
model = Sequential()
model.add(LSTM(60, activation = 'tanh', input_shape=(train_X.shape[1], train_X.shape[2])))
model.add(Dropout(0.5))
model.add(Dense(1, activation = 'linear'))
model.compile(loss='mse', optimizer='adam')
# fit network
history = model.fit(train_X, train_y, epochs=200, batch_size=15, validation_data=(test_X, test_y), verbose=2, shuffle=False)
# plot history
pyplot.plot(history.history['loss'], label='train')
pyplot.plot(history.history['val_loss'], label='test')
pyplot.legend()
pyplot.savefig(RESULTS_DIR / 'loss_history.png', dpi=150)
pyplot.close()
 
# make a prediction
xhat = model.predict(train_X)
train_X = train_X.reshape((train_X.shape[0], train_X.shape[2]))
yhat = model.predict(test_X)
test_X = test_X.reshape((test_X.shape[0], test_X.shape[2]))
for i in range(7):
    zhat = model.predict(act_X)
    act_X[:6,0,0] = act_X[1:7,0,0]
    act_X[-1,0,0] = zhat[-1,0]
act_X = act_X.reshape((act_X.shape[0], act_X.shape[2]))

# invert scaling for forecast
inv_xhat = np.concatenate((xhat, train_X[:, 1:]), axis=1)
inv_xhat = scaler.inverse_transform(inv_xhat)
inv_xhat = inv_xhat[:,0]
inv_yhat = np.concatenate((yhat, test_X[:, 1:]), axis=1)
inv_yhat = scaler.inverse_transform(inv_yhat)
inv_yhat = inv_yhat[:,0]
inv_zhat = np.concatenate((zhat,act_X[:,1:]), axis=1)
inv_zhat = scaler.inverse_transform(inv_zhat)
inv_zhat = inv_zhat[:,0]
# invert scaling for actual
train_y = train_y.reshape((len(train_y), 1))
inv_x = np.concatenate((train_y, train_X[:, 1:]), axis=1)
inv_x = scaler.inverse_transform(inv_x)
inv_x = inv_x[:,0]
test_y = test_y.reshape((len(test_y), 1))
inv_y = np.concatenate((test_y, test_X[:, 1:]), axis=1)
inv_y = scaler.inverse_transform(inv_y)
inv_y = inv_y[:,0]

# calculate RMSE
trainRMSE = sqrt(mean_squared_error(inv_x, inv_xhat))
trainR2 = r2_score(inv_x, inv_xhat)
print('Train RMSE: %.3f' % trainRMSE)
print('Train R2: %.3f' % trainR2)
testRMSE = sqrt(mean_squared_error(inv_y, inv_yhat))
testR2 = r2_score(inv_y, inv_yhat)
print('Test RMSE: %.3f' % testRMSE)
print('Test R2: %.3f' % testR2)
with open(RESULTS_DIR / 'metrics.txt', 'w') as f:
    f.write('Train RMSE: %.3f\nTrain R2: %.3f\nTest RMSE: %.3f\nTest R2: %.3f\n' % (trainRMSE, trainR2, testRMSE, testR2))

# plot baseline and predictions
actualData = np.append(inv_x,inv_y)
actualDataset = DataFrame(actualData)
actualDataset.to_csv(RESULTS_DIR / 'GWL_1Actual.csv',header=False,index=False)

#shift train prediction to save and plot
trainPredictPlot = np.empty_like(actualData)
trainPredictPlot[:] = np.nan
trainPredictPlot[:len(inv_xhat)] = inv_xhat
trainData = DataFrame(trainPredictPlot)
trainData.to_csv(RESULTS_DIR / 'GWL_2Train.csv',header=False,index=False)

#shift test prediction to save and plot 
testPredictPlot = np.empty_like(actualData)
testPredictPlot[:] = np.nan
testPredictPlot[len(inv_xhat):] = inv_yhat
testData = DataFrame(testPredictPlot)
testData.to_csv(RESULTS_DIR / 'GWL_3Test.csv',header=False,index=False)

actData = DataFrame(inv_zhat)
actData.to_csv(RESULTS_DIR / 'predout.csv', header=False,index=False)


# Plot baseline and prediction
pyplot.figure(figsize=(12, 6))
pyplot.plot(actualDataset, label='Actual Data')
pyplot.plot(trainPredictPlot, label='Train Predictions')
pyplot.plot(testPredictPlot, label='Test Predictions')

# Set y-axis label without any modifications
pyplot.ylabel('Groundwater Level')  # y축 레이블 설정

# Set x-axis to the dates from the CSV file (8 equally spaced ticks)
dates = dataset.index[:len(actualDataset)]  # Assuming dates are in the index of your original dataset
num_dates = len(dates)
tick_indices = np.linspace(0, num_dates - 1, 8).astype(int)
tick_labels = dates[tick_indices]

pyplot.xticks(ticks=tick_indices, labels=tick_labels, rotation=45)

pyplot.title('Groundwater Level Predictions')
pyplot.xlabel('Date')
pyplot.ylabel('Groundwater Level (m)')
pyplot.legend()
pyplot.tight_layout()
pyplot.savefig(RESULTS_DIR / 'prediction.png', dpi=150)
pyplot.close()
