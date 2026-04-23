# %% [markdown]
# # Problem Background: The Great Migration
# 
# **Year: 3050**
# 
# The world as we knew it has changed drastically. After decades of conflict, disease, and a relentless zombie apocalypse, the human race faces extinction. The relentless hordes of the undead have ravaged cities, reduced populations, and devastated the planet's ecosystems. 
# 
# In a desperate bid for survival, the remaining factions of humanity have united to embark on a monumental journey to a new home: **Earth Junior**, a distant planet believed to be free from the scourge of the undead. 
# 
# As they prepare for this monumental journey, the survival of the human race hinges on their ability to screen potential passengers at the spaceship station. It is crucial that no zombies are allowed to enter the spacecraft, as even a single infected individual could jeopardize the entire mission and the future of humanity.
# 
# In this dire situation, you find yourself as the last surviving machine learning engineer, tasked with developing a screening model to predict the zombie-ness of a person. A high human-zombie score would mean the person is likely to be a zombie. The fate of the human race depends on your expertise in machine learning, and you must create a reliable system to ensure the success of this migration to 'Earth Junior'.
# 

# %% [markdown]
# # Programming Assignment 2: Task 1 -- Linear Regression  [100 Marks]
# 
# ### Introduction
# 
# In this assignment, you will be implementing Linear Regression and Logistic Regression models for the provided dataset from scratch, and will be familiarizing yourself with the corresponding scikit-learn APIs. A description of the problem statement is given at the start of each part.
# 
# After this notebook you should be able to:
# 
# - Set up simple regression tasks.
# 
# - Understand the working of Linear Regression models and simple data preprocessing.
# 
# - Implement Linear Regression models using simple `numpy`.
# 
# Have fun!
# 
# ### Instructions
# 
# - Follow along with the notebook, filling out the necessary code where instructed.
# 
# - <span style="color: red;">Read the Submission Instructions and Plagiarism Policy in the attached PDF.</span>
# 
# - <span style="color: red;">Make sure to run all cells for credit.</span>
# 
# - <span style="color: red;">Do not remove any pre-written code.</span> We will be using the `print` statements to grade your assignment.
# 
# - <span style="color: red;">You must attempt all parts.</span> Do not assume that because something is for 0 marks, you can leave it - it will definitely be used in later parts.
# 
# - <span style="color: red;">Do not use unauthorized libraries.</span> You are not allowed to use `sklearn` in Part A of both tasks. Failure to follow these instructions will result in a serious penalty.

# %% [markdown]
# # Human-Zombie Dataset
# 
# This dataset simulates human and zombie characteristics based on various lifestyle and physical traits. The dataset contains 1,000 entries, each with features that correlate with a continuous "Human-Zombie Score" ranging from 0 (complete human) to 100 (complete zombie).
# 
# This generation of human race has smart-chips embedded in their bloodstream that can keep track of and record all these features.
# 
# ## Features
# 
# - **Height (cm):** The height of the individual measured in centimeters, it decreases with zombie score because zombies are known to shrink in height.
# 
# - **Weight (kg):** The weight of the individual measured in kilograms. Zombies tend to have a lower weight because of loss of muscle mass, tissue, organs (and soul??).
# 
# - **Screen Time (hrs):** The average number of hours spent in front of screens daily. This feature increases with the human-zombie score, reflecting a more sedentary lifestyle.
# 
# - **Junk Food (days/week):** The average number of days per week the individual consumes junk food. This feature also increases with the human-zombie score, indicating poorer dietary habits.
# 
# - **Physical Activity (hrs/week):** The total hours spent on physical activities per week. This feature decreases as the human-zombie score increases, suggesting a decline in physical activity.
# 
# - **Task Completion (scale):** Scale from 0 to 10 representing how often tasks are completed on time (0 = always on time, 10 = never on time). This score decreases with a higher human-zombie score, indicating declining productivity.
# 
# - **Human-Zombie Score:** A continuous score from 0 to 100 representing the degree of "zombie-ness" of the individual, where 0 is fully human and 100 is completely zombie-like.
# 
# ## Usage
# 
# This dataset can be used for various analyses, including regression modeling to predict the human-zombie score based on lifestyle and physical traits.
# 

# %% [markdown]
# ## Multivariate Linear Regression
# 
# In this part, you will implement multivariate linear regression (from scratch) to predict the the human-zombie score during screening before the person can be allowed to enter the spaceship.
# 
# To do this, you have the human-zombie-datset.csv containing 1000 examples of the features described above and their scores.
# 
# Each one of these input features is stored using a different scale. The features include ranges 0-10, 17-100 and some between 130-200.  This is often the case with real-world data, and understanding how to explore and clean such data is an important skill to develop.
# 
# A common way to normalize features that use different scales and ranges is:
# 
# - Subtract the mean value of each feature from the dataset.
# 
# - After subtracting the mean, additionally scale (divide) the feature values by their respective standard deviations.
# 
# Note: We only use examples of the train set to estimate the mean and standard deviation.
# 
# You have to follow exactly the same steps as above i.e. implement hypothesis, cost function and gradient descent for multivariate linear regression to learn parameters $\theta$ using train set. Finally, report the cost (error) using your learned parameters $\theta$ on test set.
# 
# **Note:** Use the slides as a reference to write the gradient descent algorithm from scratch for this problem.

# %% [markdown]
# ### Part A: Implementation from Scratch (75 Marks)
# 
# #### Imports
# 
# Start off with importing in the required libraries. Note that you are **only** allowed to use `sklearn`'s train_test_split in this part and no other function from `sklearn`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pandas as pd

# %% [markdown]
# #### Preparing Data
# 
# Load in your dataset and perform train-test split. Apply preprocessing steps to cater to missing values, categorical variables etc. if necessary. [5 points]

# %%

dataset_1=pd.read_csv('data/human_zombie_dataset_v5.csv')
dataset=dataset_1.copy() 
# print(dataset.head())
# making zero values in any column the mean of that column
# for i in dataset.columns:
#     dataset[i]=dataset[i].replace(0,dataset[i].mean())

# dataset doesnt need preprocessing as  no missing values or categiorical
    

# %%
# train-test-split and shapes checking
X = dataset.drop('Human-Zombie Score', axis=1)
y = dataset['Human-Zombie Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=28)

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

X_train = np.c_[np.ones(X_train.shape[0]), X_train]  # Adding the  bias 
X_test = np.c_[np.ones(X_test.shape[0]), X_test] 
#

X_train = pd.DataFrame(X_train)
X_test = pd.DataFrame(X_test)

# print(X_train.head())    

# %% [markdown]
# #### Normalizing Data  [20 marks]
# 
# For models like Linear/Logistic Regression, and even for Neural Networks, Standardization/Normalization is a non-negotiable step in the preprocessing stage. You would find your model **broken** if you do not normalize your data.
# 
# One nice way to implement this is to create a class, `StandardScaler` that can be used to store the mean and standard deviation of each feature of the training set. The `StandardScaler` class also has two functions, `fit` and `transform`.
# 
# - The `fit` function is used to calculate the mean and standard deviation of each feature of the training set. [10 points]
# 
# - The `transform` function is used to transform all the features using the corresponding mean and standard deviation, i.e. subtracting the mean and dividing by the standard deviation. [10 points]
# 
# A very subtle and important point to note here is that the mean and standard deviation should be calculated only on the training set, and then applied to the test set. This is because in real-world scenarios, we do not have access to the test set, and hence we cannot calculate the mean and standard deviation of the test set.

# %%
class StandardScalar:
    def __init__(self,X):
        self.mean=0
        self.std=0
        self.fit(X)
    def fit(self,X):
        self.mean=np.mean(X,axis=0)
        self.std=np.std(X,axis=0)
    def transform(self,X):
        return (X-self.mean)/self.std
    
for column in X_train.columns:
    if column == 0:
        continue
    scalar = StandardScalar(X_train[column])
    X_train[column] = scalar.transform(X_train[column])
    X_test[column] = scalar.transform(X_test[column])   


# print(X_train.head())

# %% [markdown]
# #### Gradient Descent
# 
# Now that your data is ready, you can start implementing the gradient descent algorithm. You can use the slides as a reference.
# 
# You should be creating a class `LinearRegression`, similar to the design followed for `kNearestNeighbours` in the previous assignment. This means implementing the following methods:
# 
# - `__init__`: The constructor of the class. You can initialize any variables, like the learning rate and the number of iterations, here. [5 points]
# 
# - `fit`: This method will be used to train your model. It should take in the training data and labels as parameters, and learn the parameters using gradient descent. Save the loss values after every iteration in a list, and return it (for plotting later). [20 points]
# 
# - `predict`: This method will be used to predict the labels for a given set of test data. It should take in the test data as a parameter, and return the predicted labels. [10 points]
# 
# - `score`: This method will be used to calculate the mean square error for the test data. It should take in the test data and labels as parameters, and return the mean square error. Note that this is a unique case where the loss function and the final reported metric are the same. [10 points]
# 
# Plot the cost function, and print your mean square error for both the train and test set. [5 points]

# %%
class LinearRegression:
    def __init__(self,learning_rate,epochs):
        self.lr=learning_rate
        self.epochs=epochs
        self.weight= 0
        self.bias= 0
    def fit(self,X,y):
        num_columns=X.shape[1]
        num_rows=X.shape[0]
        self.weight=np.zeros(num_columns)
        losses=[]
        for i in range(self.epochs):
            y_pred=np.dot(X,self.weight)
            # print(y_pred)
            gradient_weights= 1/num_rows * np.dot(X.T,(y_pred-y))
            gradient_bias= 1/num_rows * np.sum(y_pred-y)
            self.weight=self.weight-self.lr*gradient_weights
            self.bias=self.bias-self.lr*gradient_bias
            loss= (1/(2*num_rows) )* np.sum((y_pred-y)**2)
            # print('Epoch:',i,'Loss:',loss)  
            losses.append(loss)

        return losses

    def predict(self,X):
        predictions= np.dot(X,self.weight) 
        return predictions
    
    def score(self,X,y):
        y_pred= self.predict(X)
        num_rows=X.shape[0]
        mse= (1/(2*num_rows) )* np.sum((y_pred-y)**2)
        return mse


model = LinearRegression(0.001,10000)
losses = model.fit(X_train, y_train)
mse_train = model.score(X_train, y_train)
mse_test = model.score(X_test, y_test)
print('Train MSE:', mse_train)
print('Test MSE:', mse_test)

plt.plot(losses)
plt.title('Cost vs Epochs for Linear')
plt.xlabel('Epochs')
plt.ylabel('COst')
plt.show()



        


# %% [markdown]
# ### Part B: Regularized Linear Regression Using Scikit-learn (25 Marks)
# 
# Now, you'll use the [scikit-learn](https://scikit-learn.org/stable/index.html) to implement [Linear Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html), [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html#sklearn.linear_model.Ridge), [Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html#sklearn.linear_model.Lasso), [Elastic Net](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html#sklearn.linear_model.ElasticNet) and apply them to the human-zombie dataset.
# 
# Try out different values of regularization coefficient (known as `alpha` in `sklearn`) and use the [Mean Squared Error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html) to report loss with each regression.
# 
# Finally, plot the regularization coefficients alpha (x-axis) with learned parameters $\theta$ (y-axis) for Ridge and Lasso. Please read [this blog](https://scienceloft.com/technical/understanding-lasso-and-ridge-regression/) to get better understanding of the desired plots.
# 

# %% [markdown]
# #### Importing Libraries
# 
# You have to use scikit-learn for this task

# %%

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error

# %% [markdown]
# #### Linear Regression (using `sklearn`)
# 
# Use the [Mean Squared Error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html) to find loss and print it. [5 points]

# %%

lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred_train = lin_reg.predict(X_train)
y_pred_test = lin_reg.predict(X_test)
mse_train = mean_squared_error(y_train, y_pred_train)/2
mse_test = mean_squared_error(y_test, y_pred_test)/2
print('Train MSE:', mse_train)
print('Test MSE:', mse_test)



# %% [markdown]
# #### Ridge
# 
# Use the [Mean Squared Error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html) to find loss and print it. Also plot the regularization coefficients alpha (x-axis) with learned parameters $\theta$  (y-axis) for Ridge. [5 points + 2.5 for correct plot]

# %%
alppha_values = np.logspace(-5, 6, 100)
theta_values = []
for alpha in alppha_values:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train, y_train)
    theta_values.append(ridge.coef_)
    y_pred_train = ridge.predict(X_train)
    y_pred_test = ridge.predict(X_test)
    mse_train = mean_squared_error(y_train, y_pred_train)/2
    mse_test = mean_squared_error(y_test, y_pred_test)/2
    print('Train MSE:', mse_train)
    print('Test MSE:', mse_test)

plt.plot(np.log10(alppha_values), theta_values)
plt.title('Ridge')
plt.xlabel('log10 of Alpha')
plt.ylabel('Theta')
plt.show()




# %% [markdown]
# #### Lasso
# 
# Use the [Mean Squared Error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html) to find loss and print it. Also plot the regularization coefficients alpha (x-axis) with learned parameters $\theta$  (y-axis) for Lasso. [5 points + 2.5 for correct plot]

# %%


alppha_values = np.logspace(-5, 6, 1000)
theta_values = []
for alpha in alppha_values:
    lasso = Lasso(alpha=alpha)
    lasso.fit(X_train, y_train)
    theta_values.append(lasso.coef_)
    y_pred_train = lasso.predict(X_train)
    y_pred_test = lasso.predict(X_test)
    mse_train = mean_squared_error(y_train, y_pred_train) /2
    mse_test = mean_squared_error(y_test, y_pred_test) / 2
    print('Train MSE:', mse_train)
    print('Test MSE:', mse_test)


plt.plot(np.log10(alppha_values), theta_values)
plt.title('Lasso')
plt.xlabel('log10 of Alpha')
plt.ylabel('Theta')
plt.show()

# %% [markdown]
# #### Elastic Net
# 
# Use the [Mean Squared Error](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_squared_error.html) to find loss and print it. [5 points]

# %%

alphas= np.logspace(-5,6,100)
for i in alphas:
    elastic = ElasticNet(alpha=i)
    elastic.fit(X_train, y_train)
    y_pred_train = elastic.predict(X_train)
    y_pred_test = elastic.predict(X_test)
    mse_train = mean_squared_error(y_train, y_pred_train)/2
    mse_test = mean_squared_error(y_test, y_pred_test)/2
    print('Train MSE:', mse_train)
    print('Test MSE:', mse_test)





