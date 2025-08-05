from sklearn.linear_model import LogisticRegression,Perceptron
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mlxtend.plotting import plot_decision_regions
from sklearn.pipeline import make_pipeline
from sklearn.datasets import make_moons,make_classification



# Generate U-shaped data
X, y = make_moons(n_samples=300, noise=0.2, random_state=42)

#Multiclass Classification Problems
X1,y1=make_classification(n_samples=300,n_features=2,n_informative=2,n_redundant=0,n_classes=3,n_clusters_per_class=1,random_state=42)

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(15,7))


def update(frames):
    ax1.clear()
    ax2.clear()

    model1=make_pipeline(PolynomialFeatures(degree=frames),LogisticRegression())
    model2=make_pipeline(PolynomialFeatures(degree=frames),LogisticRegression())
    model1.fit(X,y)
    model2.fit(X1,y1)
    plot_decision_regions(X,y,clf=model1,legend=2,ax=ax1)
    plot_decision_regions(X1,y1,clf=model2,legend=3,ax=ax2)
    ax1.set_title(f"Polynomial Decision Boundary in Binary Classification :- {frames}")
    ax2.set_title(f"Polynomial Decision Boundary in Multiclass Classification :- {frames}")
    

ani=FuncAnimation(fig,update,frames=10,interval=30,blit=False)
plt.show()
    