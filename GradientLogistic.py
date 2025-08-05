from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression,Perceptron
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

X,y=make_classification(n_samples=300,n_features=2,n_classes=2,n_informative=1,n_redundant=0,n_clusters_per_class=1,random_state=42)
# plt.scatter(X[:,0],X[:,1],c=y)
# plt.show()

pc=Perceptron()
pc.fit(X,y)
# print(pc.coef_)
# print(pc.intercept_)
# print()

lr=LogisticRegression()
lr.fit(X,y)
# print(lr.coef_)
# print(lr.intercept_)

class GradientLogistic():
    def __init__(self,lr=0.001,epochs=500):
        self.lr=lr 
        self.epochs=epochs
        self.intercept_=None
        self.coef_=None
        self.ms=[]
        self.bs=[]

    def sigmoid(self,x):
        return 1/(1+np.exp(-x))
    
    def fit(self,X_train,y_train):
        X_train=np.insert(X_train,0,1,axis=1)
        weights=np.ones(X_train.shape[1])
        for i in range(self.epochs):
            ycap=self.sigmoid(np.dot(X_train,weights))
            der=np.dot((y_train-ycap),X_train)
            weights=weights+self.lr*der

            
        # print(weights)
            self.bs.append(weights[0])
            self.ms.append(weights[1:])
        # print(weights[1:])
        self.coef_=weights[1:]
        self.intercept_=weights[0]

mera=GradientLogistic()
mera.fit(X,y)

# print(mera.intercept_)
# print(mera.coef_)

synx=np.linspace(-3,3,300)

def abctomb(x,y,z):
    m1=-(x/y)
    b1=-(z/y)
    return m1,b1

m1,b1=abctomb(pc.coef_[0,0],pc.coef_[0,1],pc.intercept_)
m2,b2=abctomb(lr.coef_[0,0],lr.coef_[0,1],lr.intercept_)
m3,b3=abctomb(mera.coef_[0],mera.coef_[1],mera.intercept_)

y1=m1*synx+b1   #Perceptron
y2=m2*synx+b2   #Logistic Regression 
y3=m3*synx+b3   #Mine

fig,ax=plt.subplots()
ax.scatter(X[:,0],X[:,1],c=y)
ax.plot(synx,y1,color='black', label='Perceptron')

ax.plot(synx,y2,color='red',label='Logistic Reg.')

ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_title("Classification using Gradient Descent")
line,=ax.plot([],[],color='blue',label='Gradient')

def update(frames):
    a=mera.ms[frames]
    c=mera.bs[frames]
    m,b=abctomb(a[0],a[1],c)
    ytemp=m*synx+b
    line.set_data(synx,ytemp)
    return line,
ax.legend()
ani=FuncAnimation(fig,update,frames=mera.epochs,interval=60)
plt.show()