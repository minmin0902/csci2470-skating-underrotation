"""COCO17 graph: identity, normalized inward edges, normalized reverse edges."""
import numpy as np

EDGES = [(0,1),(0,2),(1,3),(2,4),(0,5),(0,6),(5,6),(5,7),(7,9),
         (6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]


class Graph:
    def __init__(self):
        def adjacency(edges):
            a=np.zeros((17,17),np.float32)
            for i,j in edges:a[j,i]=1
            degree=a.sum(0);degree[degree==0]=1
            return a/degree
        self.A=np.stack([np.eye(17,dtype=np.float32),adjacency(EDGES),adjacency([(j,i) for i,j in EDGES])])
