import numpy as np

hu = [-1000, -500, 40, 400]
print([h+1000 for h in hu])
a = np.array(hu)
print(a+1000)
print((a+1000)/1400)
print([1,2]*2)
print(np.array([1,2])*2)


print("this is exercise 1")
x = np.array([-1200, -1000, 300, 600])
print((np.clip(x, -1000, 400)+1000)/1400)