# Split data ipipnto training and testing sets
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# from pathlib import Path
from sklearn.model_selection import train_test_split

# path  = "/home/kenshin/Desktop/DataProject/multilayer-per`ceptron/data.csv"
path  ="/goinfre/mbouderr/Multilayer-perceptron/data.csv"
def load_csv(Path):
    col_names = [
    'id', 'diag',
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se',
    'smoothness_se', 'compactness_se', 'concavity_se',
    'concave_points_se', 'symmetry_se', 'fractal_dimension_se',
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst',
    'smoothness_worst', 'compactness_worst', 'concavity_worst',
    'concave_points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]
    df  = pd.read_csv(Path,header=None ,names=col_names )
    df =  pd.read_csv('data.csv', header=None, names=col_names)
    return df

def encode_diag(df):
    df['diag_encoded'] = df['diag'].map({'B': 0, 'M': 1})
    features = df.drop(columns=['id', 'diag', 'diag_encoded'])
    diagnosis_corr = features.corrwith(df['diag_encoded'])
    diagnosis_corr = diagnosis_corr.reindex(
    diagnosis_corr.abs().sort_values(ascending=False).index) 
    return df
def proceed_split(df):
    df2 = df.drop(columns=['symmetry_se','texture_se','fractal_dimension_mean','smoothness_se','fractal_dimension_se','concavity_se','compactness_se'])
    x = df2[['radius_mean', 'texture_mean', 'perimeter_mean',
       'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean',
       'concave_points_mean', 'symmetry_mean', 'radius_se', 'perimeter_se',
       'area_se', 'concave_points_se', 'radius_worst', 'texture_worst',
       'perimeter_worst', 'area_worst', 'smoothness_worst',
       'compactness_worst', 'concavity_worst', 'concave_points_worst',
       'symmetry_worst', 'fractal_dimension_worst']]
    y = df['diag_encoded']
    x_train , x_valid, y_train , y_valid = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
    return x_train , x_valid, y_train , y_valid

def standarisation(x_train , x_valid):
    mean  =  x_train.mean()
    std =  x_train.std()
    x_train=  (x_train-mean)/std
    x_valid = (x_valid-mean)/std
    return x_train , x_valid


import numpy as np
import matplotlib.pyplot as plt


def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    matrix = np.zeros((2, 2), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        matrix[actual, predicted] += 1

    return matrix


def plot_predictions(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(cm, cmap="Blues")

    # Color bar
    fig.colorbar(image, ax=ax)

    # Labels
    classes = ["Benign (B)", "Malignant (M)"]

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)

    ax.set_xlabel("Predicted diagnosis")
    ax.set_ylabel("Actual diagnosis")
    ax.set_title("Confusion Matrix")

    # Display values inside cells
    threshold = cm.max() / 2

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=16,
                fontweight="bold"
            )

    plt.tight_layout()
    plt.show()

    return cm


init_df = load_csv(path)
raw_df =  encode_diag(init_df)
x_train_ , x_valid_, y_train , y_valid =  proceed_split(raw_df)
x_train , x_valid = standarisation(x_train_, x_valid_)
# print(x_train)
