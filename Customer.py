#Importing Dependencies
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.cluster import KMeans

#Loading Data from csv file to pandas Dataframe
customer_data=pd.read_csv(r"C:\Users\dell\Downloads\archive\Mall_Customers.csv")
customer_data.head()

# finding the Number of rows and columns
customer_data.shape

#Checking for the missing value 
customer_data.isnull().sum()

x=customer_data.iloc[:,[3,4]].values

# WCSS -> WITHIN CLUSTER SUM OF SQUARES
# finding wcss value for diff no of clusters
wcss=[]

for i in range(1,11):
    kmeans=KMeans(n_clusters=i,init='k-means++',random_state=42)
    kmeans.fit(x)

    wcss.append(kmeans.inertia_)
    
    sns.set()
plt.plot(range(1,11),wcss)
plt.title('The Elbow Point Graph')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

kmeans=KMeans(n_clusters=5,init='k-means++',random_state=0)

Y=kmeans.fit_predict(x)


# PLot Graph
plt.figure(figsize=(6,6))
plt.scatter(x[Y==0,0],x[Y==0,1], s=50,c='green',label='Cluster 1')
plt.scatter(x[Y==1,0],x[Y==1,1], s=50,c='red',label='Cluster 2')
plt.scatter(x[Y==2,0],x[Y==2,1], s=50,c='yellow',label='Cluster 3')
plt.scatter(x[Y==3,0],x[Y==3,1], s=50,c='violet',label='Cluster 4')
plt.scatter(x[Y==4,0],x[Y==4,1], s=50,c='blue',label='Cluster 5')

plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=100,c='cyan',label='Centroids')

plt.title('Customer Group')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')