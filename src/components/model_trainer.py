import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor
from sklearn.ensemble import AdaBoostRegressor,RandomForestRegressor,GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

from src.logger import logging
from src.exception import CustomException
from src.utils import save_object,evaluate_model

@dataclass
class ModelTrainerConfig:
    model_obj_file_path = os.path.join('artifact','model_trainer.pkl')

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_training(self,train_arr,test_arr,preprocessor_path):
        try:
            logging.info('Spliting training and test input data')
            X_train,y_train,X_test,y_test = (train_arr[:,:-1],train_arr[:,-1],test_arr[:,:-1],test_arr[:,-1])

            models = {
                'Random Forest': RandomForestRegressor(),
                'Decision Tree': DecisionTreeRegressor(),
                'Gradient Boosting': GradientBoostingRegressor(),
                'Linear Regression': LinearRegression(),
                'K-Nearest Neighbours': KNeighborsRegressor(),
                'XGBoosting': XGBRegressor(),
                'CatBoosting': CatBoostRegressor(verbose=False),
                'AdaBoosting': AdaBoostRegressor(),
            }

            params = {
            
                'Random Forest': {
                    'criterion': ['squared_error', 'absolute_error', 'poisson'],
                    'max_features': ['sqrt', 'log2', None],
                    'n_estimators': [8,16,32,64,128,256]
                },
                'Decision Tree': {
                    'splitter': ['best', 'random'],
                    'criterion': ['squared_error', 'absolute_error', 'poisson'],
                    'max_features': ['sqrt', 'log2']

                },
                'Gradient Boosting': {
                    'loss': ['squared_error', 'absolute_error', 'huber', 'quantile'],
                    'learning_rate': [0.1,0.05,0.01,0.001],
                    'subsample': [0.6,0.7,0.75,0.8,0.85,0.9],
                    'criterion': ['squared_error', 'friedman_mse'],
                    #'max_features': ['sqrt', 'log2','auto'],
                    'n_estimators': [8,16,32,64,128,256]
                },
                'Linear Regression': {},
                'K-Nearest Neighbours': {
                    'n_neighbors': [5,7,9,11],
                    'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
                    'weights': ['uniform', 'distance']
                },
                'XGBoosting': {
                    'learning_rate': [0.1,0.05,0.01,0.001],
                    'n_estimators': [8,16,32,64,128,256]
                },
                'CatBoosting': {
                    'depth': [6,8,10],
                    'learning_rate': [0.1,0.05,0.01,0.001],
                    'iterations': [30,50,100]
                },
                'AdaBoosting': {
                    'loss': ['linear', 'square', 'exponential'],
                    'learning_rate': [0.1,0.05,0.01,0.001],
                    'n_estimators': [8,16,32,64,128,256]
                },
                        
        }

            models_report:dict = evaluate_model(X_train=X_train,y_train=y_train,X_test=X_test,y_test=y_test,models=models,param=params)

            best_model_score = max(sorted(models_report.values()))

            best_model_name = list(models_report.keys())[list(models_report.values()).index(best_model_score)]

            best_model = models[best_model_name]

            if best_model_score<0.6:
                raise CustomException('No best model found')

            logging.info('best model found for both train and test data')
            save_object(file_path=self.model_trainer_config.model_obj_file_path,obj=best_model)
            logging.info('Saved model')
            return (best_model_name,best_model_score)
        except Exception as e:
            raise CustomException(e,sys)