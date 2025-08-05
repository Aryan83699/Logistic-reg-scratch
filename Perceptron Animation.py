from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression,Perceptron
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation

X,y=make_classification(n_samples=200,n_features=2,n_informative=1,n_redundant=0,n_classes=2,n_clusters_per_class=1,random_state=42)

# sns.scatterplot(x=X[:,0],y=X[:,1],hue=y)
# plt.show()

# Implementing using Logistic Regression 
L=LogisticRegression()
L.fit(X,y)
# print('Logistic Regression')
# print(L.coef_)
# print(L.intercept_)

#Implementing using Perceptron Trick
P=Perceptron()
P.fit(X,y)
# print("")
# print("Perceptron Trick")
# print(P.coef_)
# print(P.intercept_)

# Converting the aX+bY+Z into mX+b form
def abc2mb(a,b,c):
    m=-(a/b)
    b=-(c/b)
    return m,b

#Creating own Perceptron Class

class perceptron:
    def __init__(self,epochs=600,lr=0.1):
        self.lr=lr 
        self.epochs=epochs
        self.intercept_=None
        self.coef_=None
        self.ms=[]
        self.bs=[]

    def step(self,x):
        return 1 if x>0 else 0
    
    def fit(self,X,y):
        
        X=np.insert(X,0,1,axis=1)
        weights=np.ones(X.shape[1])
        
        for i in range(self.epochs):
            j=np.random.randint(0,200)
            y_cap=self.step(np.dot(X[j],weights))
            weights=weights+self.lr*(y[j]-y_cap)*X[j]

            self.ms.append(weights[1:])
            self.bs.append(weights[0])
        
        self.coef_=weights[1:]
        self.intercept_=weights[0]
    
    def predict(self,X_test):
        return X_test*self.coef_+self.intercept_


mp=perceptron()
mp.fit(X,y)
# print(mp.ms)
# print(mp.bs)
# print()
# print('Mera Perceptron')
# print(mp.coef_)
# print(mp.intercept_)


syn_x=np.linspace(-3,3,200)
m1,b1=abc2mb(L.coef_[0,0],L.coef_[0,1],L.intercept_)
m2,b2=abc2mb(P.coef_[0,0],P.coef_[0,1],P.intercept_)
m3,b3=abc2mb(mp.coef_[0],mp.coef_[1],mp.intercept_)
y1=m1*syn_x+b1
y2=m2*syn_x+b2
y3=m3*syn_x+b3

# sns.scatterplot(x=X[:,0],y=X[:,1],hue=y)
# sns.lineplot(x=syn_x,y=y1,label='Logistic',color='orange')
# sns.lineplot(x=syn_x,y=y2,label='Perceptron',color='black')
# sns.lineplot(x=syn_x,y=y3,label='Mine',color='red')
# plt.title("Mahayudh")
# plt.show()


fig,ax=plt.subplots(figsize=(15,6))
ax.scatter(x=X[:,0],y=X[:,1],c=y)
ax.plot(syn_x,y1,label='Logistic',color='orange',lw=5)
ax.plot(syn_x,y2,label='Perceptron',color='black',lw=5)
ax.set_xlim(-3,3)
ax.set_ylim(y.min()-2,y.max()+1)

line,=ax.plot([],[],color='red',lw=2,label='self_perceptron')
# title=ax.text(0.5,1.01,"",transform=ax.transAxes,ha='center')

ax.set_title("Perceptron with Step Function")

def init():
    line.set_data([],[])
    return line,

def update(frames):
    a=mp.ms[frames]
    b=mp.bs[frames]

    m,b=abc2mb(a[0],a[1],b)
    temp_y=m*syn_x+b

    line.set_data(syn_x,temp_y)
    # title.set_text(f"frame {frames}")
    return line,

ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.legend()

ani=FuncAnimation(fig,update,blit=True,init_func=init,frames=mp.epochs,repeat=True,interval=60)
plt.show()