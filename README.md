# Predictive Maintenance Copilot (Machine Learning Side)

### By I Kadek Fredly Sukrata

**Development Background**
- Energy Company (Power Plant, Mining, Oil & Gas) operates hundreds critical machine, such as turbine, generator, drilling machine, etc. If a failure happen way too sudden, it'll cost the company from downtime, machine damages, even the worker safety. 
- Problems:
    1. Machine sensors is available, but it's hard and slow to interpret it
    2. Technical teams need predictive and maintenance recommendation based on data
    3. Manually doing it will slow the response and increase the maintenance cost 

- Development Scope:
    1. Anomaly detection based on data from machine sensor
    2. Maintenance recommendation

- Development Purpose:
    1. Helps engineers, and mechanics to make data-driven decision faster
    2. Lowering the risk of sudden downtime

**Development Environment**
- Python Version 3.10.19 | CUDA Version 13.0 | Driver 580.95.05 (Linux)
- All the Python library requirements are available in `requirements.txt`

**Development Dataset**
- [Machine Predictive Maintenance Classification - Kaggle](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification)
- [AI4I 2020 Predictive Maintenance Dataset - UCI ML](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

**Development Steps**
1. **Update Dataset**
    - The dataset doesn't contains any timestamp, and all of the machine data needs to be relabeled to a fix number while keeping the machine composition ratio. In conclution, the dataset needs to be updated to fit for the development second point of the scope.
    
2. **Classification Model**
    - Classification model needs to be able differentiate the failure type from every machine based on the current data from machine sensor.

3. **Forecasting Model**
    - Predictive model purpose is to predict when the machine will have a failure, and determine the failure type too.

> ## Step 1: Update Dataset
1. **Data Preprocessing**
    - Drop: UDI (Kaggle) or UID (UCI ML)
        - UID is just the dataset index, they don't hold any value. Other than that, it'll make the model include it as one of the features to predict.
    - Drop: Random Value
        - Every data with Random Failure for its `Failure Type` doesn't really have any pattern and happen regardless of the condition of the machine (The explaination quoted from UCI ML).
    - Drop: Ambiguous `Target` and `Failure Type`
        - There are multiple data points that has No Failure as its `Failure Type` but the `Target` valued as 1.
        - Normally, No Failure will has `Target` value as 0.
        - `Suggestions`: You could just change the `Target` value, but I choose to drop it.
    - Dataset Split
        - Dataset split done by splitting it based on the `Type` of the machine. There are three types of machines, L-sized, M-sized, and H-sized.
        - With this split, we could prepare the data augmentation to make the dataset has a similar ratio as the original.
        - Based on my case: The ratio of splitted dataset is 6 (L-sized) : 3 (M-sized): 1 (H-sized)
        
2. **Data Augmentation**
    - It's just a simple and small data augmentation. I done it just to round the number of data points for every machine type, so it aligns with the ratio.
    - This is done using `resampling`
    - L-sized Machine: 2 resampling
    - M-sized Machine: 9 resampling
    - H-sized Machine: 16 resampling  

3. **Update Product ID**
    - Based on some discussion with my team, we decided to make the number of machine that we'll be using for this project is 20 machines while keeping the ratio in mind.
    - Ratio: 6 (L-sized) : 3 (M-sized): 1 (H-sized)
    - Number of Machine: 20 [12 (L-sized) : 6 (M-sized): 2 (H-sized)]

4. **Maintenance Gap**
    - Before doing this step, the dataset needs to be sorted based on the new `Product ID` and `Tool wear [min]`. To prevent mixing the data point from different type of machine and keeping the `Tool wear [min]` keep increasing, instead of changing randomly.
    - Based on my meeting with my Advisor and my team, we decided to make some assumption for when the maintenance should be done, and for how long. Since neither of my teammates have any experience in the industry just yet.
    - Maintenance will be started after a failure happened, and it'll took 20 data points (working hours) to fix (It's a rough calculation, because some failure will actually take shorter or longer time to fix).

5. **Timestamp Feature Adddition**
    - After some discussion with my team, we decided to make dataset to have `1-hour interval`. This is done to fulfill the team's target to have a further prediction (8 - 20 working hours into the future).
    - For my team, the starting date was set to `November 1st, 2025` with `10 hours of working hours per day`. 

6. **Exporting Dataset**
    - Before exporting the dataset, we need to `combine the dataset` into one again. This was done to make each machine has their own dataset, but still in the same timeline.
    - After combining all of the dataset, we can export it to be used as the based of classification and predictive model.

> ## Step 2: Classification Model
0. **Data Understanding**
    - From both Kaggle and UCI ML, we understand why a failure happen to a machine. Here is the explanation of each failure.
        1. Tool Wear Failure (TWF)
            - The tool will be replaced of fail at a randomly selected tool wear time between 200 - 240 mins.

        2. Heat Dissipation Failure (HDF)
            - Heat dissipation causes a process failure, if the difference between air- and process temperature is below 8.6 K and the tools rotational speed is below 1380 rpm.

        3. Power Failure (PWF)
            - It's the product of torque and rotational speed (in rad/s) equals the power required for the process. If this power is below 3500 W or above 9000 W, then process fails.

        4. Overstrain Failure (OSF)
            - If the product of tool wear and torque exceeds 11,000 minNm for the L product variant (12,000 M, 13,000 H), the process fails due to overstrain.

1. **Data Preprocessing**
    - List of things need to check:
        - Drop Null-value
        - Drop Duplicated Data
        - Drop Unrelevant Features and Ambiguous Data Point, such as `'Unnamed: 0'`, `Failure Type: 'Random Value'`, and `Timestamp`
        - `Data Scaling` and `Label Encoding`
        - Export: `StandardScaler`, and `LabelEncoder` using joblib

2. **Data Augmentation**
    - Futhermore, classification model needs to be trained with either `balanced class dataset`, or `weighted class`. My approach is to do oversampling method for the minority classes using SMOTE.
    - This approach will ensure the model will try predict everything with the same attention, and preventing the model blindly predict everything as the majority class.
    - Before training the model, dataset needs to be splitted into two or three sets, for training, validation, and testing. In my case is, the dataset split into two first, 80% training, and 20% test.

3. **Training Model**
    - In `[Final]Anomaly Detection_Machine Predictive Maintenance Classification.ipynb`, I tried to use multiple Machine Learning algorithm as the approach, and the result is really good. But, I decided to use Deep Learning, because I wanted it to be run on GPU.
    - For those who wants to use ML approach, you could do it the only difference it when you're exporting and importing the model for deployment.
    - In the process of training the model, the training set will be splitted again into 80% training, and 20% validation.

4. **Model Evaluation**
    - Model training went as expected, and the model is not showing anything wrong like underfitting, or overfitting.
    ![alt text](image-2.png)
    ![alt text](image-3.png)
    ![alt text](image-4.png)

5. **Model Export**
    - Since I'm using Deep Learning approach, the model was exported to as .keras file, and the name of the model is `classification_model.keras`

> ## Step 3: Forecasting Model
1. **Data Preprocessing**
    - List of things need to check:
        - Drop Null-value
        - Drop Duplicated Data
        - Drop Unrelevant Features
        - Data Type Update: Timestamp

2. **Data Splitting**
    - Data needs to be splitted because the model will learn the way the machine works, and based on my understanding the machine behaves slightly different for each types of machine. This is done in order to get the model to be as close as the real one.
    - The dataset will be split twice; the first split is based on the machine `Type`, and the second split will be done to separate each part to its respective `Type` sets (Train, Validation, and Test).
    - Second split will be done with this ratio 80% (Train) : 10% (Validation) : 10% (Test)

3. **Data Scaling and Encoding** 
    - Applying the exported scaler and encoding that we used on Classification Model. This is done to make it the system simpler to be develop and deploy.
    - Joblib can be use to to apply it.

4. **Data Windowing**
    - All of the dataset will be went through a windowing process. This is done to make sure model have the same input size to make a forecast into the future.
    - In my case, my model is using `look_back` = 20 data points (2 working days), and the `horizon` = 10 data points (1 working day).

5. **Training Model and Saved Best Model**
    - Since there are three splittied datasets (based on machine `Type`), there'll be three model tin order to get as the best output.
    - This model was required to be done by using LSTM, or XGBoost. So, I'm gonna stick with Deep Learning approach for this model too.
    - Each epoch with better MAE result, it'll be saved automatically.

6. **Model Evaluation**
    - Model training went as expected, and the model is not showing anything wrong like underfitting, or overfitting.
    - Model L
        - **Training Result**

            Epoch 59: val_mae improved from 0.35070 to 0.34545, saving model to l_model.keras 
            
            77/77 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - loss: 0.3541 - mae: 0.3178 - val_loss: 0.3642 - val_mae: 0.3455 - learning_rate: 0.0100

        - **Testing Result**
        
            32/32 ━━━━━━━━━━━━━━━━━━━━ 0s 3ms/step - loss: 0.5305 - mae: 0.4168
        
            > Test MAE: 0.41681239008903503

    - Model M
        - **Training Result**

            Epoch 78: val_mae improved from 0.42128 to 0.42099, saving model to m_model.keras
        
            39/39 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - loss: 0.3660 - mae: 0.3352 - val_loss: 0.4586 - val_mae: 0.4210 - learning_rate: 0.0050

        - **Testing Result**

            16/16 ━━━━━━━━━━━━━━━━━━━━ 0s 3ms/step - loss: 0.4788 - mae: 0.4447 
        
            > Test MAE: 0.44472309947013855

    - Model H
        - **Training Result**

            Epoch 235: val_mae improved from 0.44824 to 0.44819, saving model to h_model.keras
        
            13/13 ━━━━━━━━━━━━━━━━━━━━ 0s 10ms/step - loss: 0.2889 - mae: 0.2853 - val_loss: 0.5955 - val_mae: 0.4482 - learning_rate: 6.2500e-04

        -  **Testing Result**

            5/5 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - loss: 0.2833 - mae: 0.3314 
        
            > Test MAE: 0.3314226567745209


> ## **Deployment**

**Explanation**
- For now (December 6, 2025), I'm still in an NDA agreement, I couldn't upload anything to GitHub, Hugging Face, or anything else. But, my backend teammates need it, so I deploy it locally using `uvicorn` and forward it using `ngrok`.

- There are two endpoints for getting the API response.
    1. /predictive-maintenance/{machine_id}
        - This endpoint will give a response of the current condition of the `machine_id`, predict when the machine will break or have a failure, and what is cause of that failure.

    2. /full-request
        - Basically same as the `/predictive-maintenance/{machine_id}` endpoint, but it's for every machine available

- Classification process will start from `time_adjustment` function to align it with the dataset, and use `fetch_data_classification` to fetch the right data poin. Then, the data point will be preprocessed with `preprocess_classification` and predicted on `/predictive-maintenance/{machine_id}` and passed data point, and result to the `response`

- Forecast process starts the same way as Classification just different function, which is from `time_adjustment` function, the fetch the required data using `fetch_data_forecast`. Then, the data points will be preprocessed on `preprocess_forecast` and the forecast will be done using `forecast_next_week`. After the forecasted data is done, it'll be predicted every single one of them to determine which one is a failure one. `get_first_failure` will be use to get the first failure from the forecasted data, and make a countdown when the failure will happen.

- Server activation can be done by following the `Server Activation.txt`