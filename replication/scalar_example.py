"""Standalone check of Eq. (1) using only the Python standard library."""
from math import isclose, tanh

def example(x, v, rate=0.1):
    def forward(w, gain):
        z = x + w * tanh(x)
        a, b = z + gain * tanh(z), z - gain * tanh(z)
        mean = (a+b)/2
        loss = ((a-mean)**2 + (b-mean)**2)/2
        return mean, loss
    initial, loss0 = forward(0.,v)
    dw = 2*v*v*tanh(x)**2*(1-tanh(x)**2)
    dv = 2*v*tanh(x)**2
    eps = 1e-5
    numeric = (forward(eps,v)[1] - forward(-eps,v)[1])/(2*eps)
    assert isclose(dw, numeric, rel_tol=1e-7, abs_tol=1e-10)
    assert isclose(initial,x) and dw>0
    moved, loss1 = forward(-rate*dw, v-rate*dv)
    fixed, loss2 = forward(0., v-rate*dv)
    assert moved < x and isclose(fixed,x) and max(loss1,loss2)<loss0
    print(f"Target {x}, gain {v}, derivative {dw:.6f}, finite difference {numeric:.6f}")
    print(f"  Original mean {initial:.6f}, disagreement {loss0:.6f}")
    print(f"  Joint update  {moved:.6f}, disagreement {loss1:.6f}")
    print(f"  Fixed input   {fixed:.6f}, disagreement {loss2:.6f}")

if __name__ == "__main__":
    for x, v in [(1.,1.), (.5,-.5), (2.,1.5)]:
        example(x,v)
