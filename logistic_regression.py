# %% [markdown]
# # Problem Background: The Great Migration
# 
# In our ongoing efforts to ensure the safety of the migration to Earth Junior, we have developed a linear regression model that produces a human-zombie score ranging from 0 to 100. This score is designed to assess the likelihood of individuals being human or zombie based on various features collected during screening.
# 
# To enhance our security measures, the spaceship station has deployed a specialized automated barrier system that utilizes the human-zombie scores to classify individuals into three distinct categories:
# 
# - **Class 0: Score Range 0-33**: **Most Likely Human**  
#   Individuals in this range will be directed straight to the spaceship for immediate boarding.
# 
# - **Class 1: Score Range 33-66**: **Need Further Tests**  
#   Those with scores in this range will be redirected to a testing facility for additional examinations to confirm their identity. They will be quarantined for a two-week observational period to ensure they do not pose a risk.
# 
# - **Class 3: Score Range 66-100**: **Most Likely Zombies**  
#   Those scoring in this highest range will be denied entry to the spaceship, as they are deemed a significant threat to the safety of the remaining human population.
# 
# This classification system aims to maximize the chances of a successful migration while ensuring that the risk of zombie infiltration is minimized.
# 

# %% [markdown]
# # Programming Assignment 2: Task 2 -- Logistic Regression  [80 Marks]
# 
# ### Introduction
# 
# In this task, you will be Logistic Regression models for the provided dataset from scratch. A description of the problem statement is given at the start of part. It is important that you display the output where asked. In case of no outputs, you will get a 0 for that part.
# 
# After this notebook you should be able to:
# 
# - Implement a classifier using Logistic Regression.
# 
# - Create a Logistic Regression model using simple `numpy`.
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
# <center>
#   <img src = "https://miro.medium.com/v2/resize:fit:1100/format:webp/1*RElrybCZ4WPsUfRwDl7fqA.png">
# </center>
# 
# One vs All (OvA) is a common technique to extend binary classifiers, like logistic regression, to handle multiclass classification tasks. For each class in the dataset, a logistic regression model is trained to distinguish that class from all other classes. For instance, for a `m` class classification, we will have `m` logistic regression classifiers in our pipeline. When making a prediction, each model outputs a probability that the instance belongs to its target class. The class with the highest probability across all models is chosen as the final prediction.
# 
# In this part, we will be going over how to implement a Multiclass Logistic Regression (OvA) model from scratch. For a review of this concept, you can go over the course slides or go over this [resource](https://www.cs.rice.edu/~as143/COMP642_Spring22/Scribes/Lect5).

# %% [markdown]
# ## Import Libraries

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# %% [markdown]
# #### Dataset
# 
# You will use the same dataset as Part A.
# 
# Load the Dataset and other necessary files.

# %%
dataset_1=pd.read_csv('data/human_zombie_dataset_v5.csv')
dataset=dataset_1.copy() 
# print(dataset.head())
# # making zero values in any column the mean of that column
# for i in dataset.columns:
#     dataset[i]=dataset[i].replace(0,dataset[i].mean())

# %% [markdown]
# # Preprocessing   [20 Marks]
# 
# In this step, you will need to make several changes to the dataset before we can proceed with the analysis. Follow the guidelines below:
# 
# 1. **Transform Labels**:  
#    Convert the labels from continuous scores to categorical labels based on the class descriptions provided earlier.  
#    This transformation is crucial for training the classifier effectively. **[5 Points]**
# 
# 2. **Perform Train-Test Split**:  
#    Split the dataset into training and testing sets (8:2), and then check the sizes of both.  
#    This step ensures that you have the right distribution of data for training and evaluation. **[5 Points]**
# 
# 3. **Normalize Data**:  
#    Utilize the `Scaler` class that you created in Part 1 to normalize the features of the dataset. **[10 Points]**
# 

# %%
# Transform Labels

# dataset['Human-Zombie Score'] = pd.to_numeric(dataset['Human-Zombie Score'], errors='coerce')
# # add a new column to the dataset called 'label' and set it to 0
# for i in range(len(dataset)):
#     if dataset['Human-Zombie Score'][i]>0 and dataset['Human-Zombie Score'][i]<=33:
#         dataset['Human-Zombie Score'][i]= "Most Likelty Human"
#     elif dataset['Human-Zombie Score'][i]>33 and dataset['Human-Zombie Score'][i]<=66:
#         dataset['Human-Zombie Score'][i]= "Need Further Tests"
#     else:
#         dataset['Human-Zombie Score'][i]= "Most Likely Zombies" 

# def labelizer(score):
#     if score <= 33:
#         return 'Most Likely Human'
#     elif score <= 66:
#         return 'Need Further Tests'
#     else:
#         return 'Most Likely Zombie'
    
def labelizer(score):
    if score <= 33:
        return 0
    elif score <= 66:
        return 1
    else:
        return 2  

dataset['Label'] = dataset['Human-Zombie Score'].apply(labelizer).astype(int)


# print(dataset['Human-Zombie Score'])        
print(dataset['Label'])

# %%
# Train Test Split
X=dataset.drop(['Human-Zombie Score','Label'],axis=1)
y=dataset['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=28)

# X_train.to_numpy()
# y_train.to_numpy()
# X_test.to_numpy()
# y_test.to_numpy()

X_train = np.c_[np.ones(X_train.shape[0]), X_train]   
X_test = np.c_[np.ones(X_test.shape[0]), X_test] 
#

X_train = pd.DataFrame(X_train)
X_test = pd.DataFrame(X_test)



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

# %% [markdown]
# ## Part A: Implementation from Scratch  [25 Marks]
# 
# Create a class, and implement the functionality described below to create a fully fledged **Regularized Logistic Regression model.**
# 
# * `sigmoid(x)`: This is the non-linear "activation" function that differentiates Logistic from plain-old Linear Regression. Refer to the formula from the slides. [5 Points]
# 
# * `cross_entropy_loss(y_true, y_pred)`: This is the loss function that will help you calculate the gradients for updating your model. Note that this is a Binary Classification task so you can use the Binary Cross Entropy function mentioned in the slides. [5 Points]
# 
# * `fit(x_train, y_train)`: This will be where you implement the Gradient Descent algorithm again, keeping in mind the differences between Linear and Logistic Regression. [5 points]
# 
# * `predict(x_test)`: predict whether the label is 0 or 1 for test reviews using learned logistic regression (use the decision threshold of 0.5) **Note: you need to return the probability and the predicted label from this function** [5 Points]
# 
# * `evaluate(y_true, y_pred)` function that calculates classification accuracy, F1 Score and confusion matrix. [5 Points]

# %%
class logistic:
    def __init__(self,learning_rate,epochs,regularization_term):
        self.lr=learning_rate
        self.epochs=epochs
        self.weight= 0
        self.reg= regularization_term
    def sigmoid(self,x):
        sig= 1/(1+np.exp(-x))
        return sig
    
    def cross_entropy(self,y,y_pred):
        # print(f"y is ", y)
        # print(f"y_pred ",y_pred)
        # print(f"1-y_pred ",1-y_pred)
        # print shape of y and y_pred
        # print(f"y shape", y.shape)
        # print(f"ypred shape",y_pred.shape)


        cross= -np.mean(y*np.log(y_pred)+(1-y)*np.log(1-y_pred))
        reg= (self.reg / (2 * len(y))) * np.sum(np.square(self.weight[1:]))
        # print(f"cross ",cross)
        # print(f"reg ",reg)
        return cross+reg
    def fit(self,X,y):
        num_columns=X.shape[1]
        num_rows=X.shape[0]
        self.weight=np.ones(num_columns)
        losses=[]
        # print(f"X is ", X)
        # print(f"y is ", y)
        for i in range(self.epochs):
            z=np.dot(X,self.weight)
            # print(f"z is", z)
            y_pred=self.sigmoid(z)
           
            gradient_weights= np.dot(X.T,(y_pred-y))/num_rows
            gradient_weights[1:]+= (self.reg/num_rows)*self.weight[1:]
            self.weight-= self.lr*gradient_weights
            loss=self.cross_entropy(y,y_pred)
            losses.append(loss)
        # print(f"losses ",losses)
        return losses
    
    def predict(self,x_test):
        logit=np.dot(x_test,self.weight)
        sig= self.sigmoid(logit)
        pred= [1 if i>0.5 else 0 for i in sig]
        return pred,sig
    
    def evaluate(self,y_true,y_pred):
        accuracy= accuracy_score(y_true,y_pred)
        f1= f1_score(y_true,y_pred)
        cm= confusion_matrix(y_true,y_pred)
        return accuracy,f1,cm
        


            

    

    

# %% [markdown]
# # Implement One vs All Classification  [10 marks]
# 
# You need to build four classifiers, one for each class, and perform the following steps for each:
# 
# 1. Create a plot with the number of iterations/epochs on the x-axis and training/validation loss on the y-axis for the evaluation dataset that we separated previously.
# 
# 2. Tune the hyperparameters, i.e., learning rate and number of epochs, to minimize the validation loss.
# 
# **Please note that the correctness of the functions you created previously depends on the plot. The curve should show a constant dip, eventually reaching a plateau.**
# 

# %%
# One-vs-Rest Classifiers
classifiers = {}
losses = {}  # To store losses for each classifier

for i in range(3):
    y_binary = (y_train == i).astype(int)  # Current positive class, use this while fitting to train data
    classifiers[i] = logistic(0.05,10000,0.05)       # declare your logistic regression model here 
    cost = classifiers[i].fit(X_train,y_binary)  
    # print(cost)               # fit on your training data and store the cost. You will need to pass y_binary along with the train data
    losses[i] = cost            # Save the cost values for plotting


plt.figure()
plt.plot(losses[0], label='Most Likely Human')
plt.plot(losses[1], label='Need Further Tests')
plt.plot(losses[2], label='Most Likely Zombie')
plt.legend()
plt.title('Losses')
plt.show()


print("Most Likely Human: ", losses[0][-1])
print("Need Further Tests: ", losses[1][-1])
print("Most Likely Zombie: ", losses[2][-1])



# %% [markdown]
# # Evaluate  [15 Marks]
# 
# It's time to run your logistic regression model on the test dataset!
# 
# - Report the accuracy, F1 score and confusion matrix for each binary classifier [10 Points]
# - Perform multiclass evaluation and report macro F1, accuracy and confusion matrix [5 marks]
# 

# %%
# Evaluate each binary classifier
results = {
    'Class': [],
    'Probs':[],
    'Accuracy': [],
    'F1 Score': [],
    'Confusion Matrix': []
}

for i in range(3):  
    predicted_class, probability = classifiers[i].predict(X_test)   # predict on your test data
    y_binary = (y_test == i).astype(int) 
    # print(f"y_binary is ", y_binary)
    # print(f"predicted_class is ",predicted_class) 
    accuracy,f1,cm= classifiers[i].evaluate(y_binary,predicted_class)  # evaluate your model using the predicted values
    # accuracy = None
    # f1 = None
    # cm = None
    
    results['Class'].append(i)
    results['Probs'].append(probability)
    results['Accuracy'].append(accuracy)
    results['F1 Score'].append(f1)
    results['Confusion Matrix'].append(cm)

results_df = pd.DataFrame(results)
print(results_df)

# %%
results_df.drop('Probs',axis=1)

# %%
# Multi class evaluations.
# Combine the probabilites of the classifiers calculated above and assign label of the classifier having the highest probability
class_labels = ['Class 0: Most Likely Human', 
                'Class 1: Further Testing', 
                'Class 2: Most Likely Zombie']

# probs_array = np.vstack(results_df['Probs'].values)

# final_predictions = np.argmax(probs_array, axis=0)

prob= np.array(results_df['Probs'].to_list()).T
# print(prob)
pred= np.argmax(prob,axis=1)
using_labels=[class_labels[i] for i in pred]


print(using_labels)

# print(final_predictions)
# print("SJDIWS")
# print(y_test)

# final_predictions = np.argmax(results_df['Probs'], axis=0)


# %%
# Calculate the macro f1, accuracy and confusion matrix for multiclass classification
accuracy = accuracy_score(y_test, pred)
f1_s= f1_score(y_test, pred, average='macro')
cm= confusion_matrix(y_test, pred)

print(f"Accuracy: {accuracy}")  
print(f"F1 Score: {f1_s}")
print(f"Confusion Matrix: \n{cm}")





# %% [markdown]
# # Part B: Use Scikit-learn  [10 Marks]
# 
# In this part, use scikit-learn’s [Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) implementation to train and test the logistic regression on the provided dataset.
# 
# Use scikit-learn’s `accuracy_score` function to calculate the [accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html), F1 score and [confusion_matrix](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) function to calculate confusion matrix on test set.
# 
# Finally, plot the confusion matrix

# %%


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


# Train the logistic regression model
model = LogisticRegression(max_iter=3000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)


accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')
cm = confusion_matrix(y_test, y_pred)


print(f'Scikit-learn Model Accuracy: {accuracy}')
print(f'Scikit-learn Model F1 Score: {f1}')
print(f'Scikit-learn Model Confusion Matrix: \n{cm}')







# %% [markdown]
# # Part C: Are You a Zombie?  [5 marks]
# Use your multiclass classifier to predict whether you are a zombie.

# %%
# Fill in these values (honestly)
height = 182               # Height in cm
weight = 63               # Weight in kg
screen_time = 10          # Screen time in hours per day
junk_food_days = 4       # Junk food consumption in days per week
physical_activity = 10    # Physical activity in hours per week
task_completion =  10     # Task completion on a scale (example range: 1-10)

# %%

X_train = X_train.drop(0, axis=1)
# print(X_train)

stdscaler=StandardScalar(X_train)
test_point = np.array([height, weight, screen_time, junk_food_days, physical_activity, task_completion])
test_point = stdscaler.transform(test_point)  # transform using your standard scaler instance

# %%

labels = {0: "Human", 1: "Needs Further Testing", 2: "Zombie"}
probs=[]
test_point = np.insert(test_point, 0, 1)
# print(test_point)
for i in range(3):  
    y_pred_class, prob = classifiers[i].predict(test_point.reshape(1,-1))    
    probs.append(prob)
combined_probs = np.column_stack([p for p in probs])
multi_class_pred = np.argmax(combined_probs, axis=1)
print("Prediction:", labels[multi_class_pred[0]])


