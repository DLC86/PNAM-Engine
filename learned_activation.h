#pragma once
#include <algorithm>
#include <cmath>

namespace pnam_learned {
// Activation IDs -9 through -14. Coefficients are layer-shared and serialized
// after each hidden bias, before the next linear layer. Readout has none.
inline int count(float code) {
    switch (int(code)) {
    case -9: case -10: case -11: return 1;
    case -12: return 2;
    case -13: return 3;
    case -14: return 5;
    default: return 0;
    }
}
inline float sigmoid(float x) { const float e=std::exp(-std::abs(x)); return x>=0?1/(1+e):e/(1+e); }
inline float softplus(float x) { return std::max(x,0.f)+std::log1p(std::exp(-std::abs(x))); }
struct Eval { float value=0, dx=0, dp[5]={}; };
inline Eval evaluate(float x, float code, const float* p) {
    Eval r;
    switch (int(code)) {
    case -9:
        r.value=x>0?x:p[0]*x; r.dx=x>0?1:p[0]; r.dp[0]=x>0?0:x; break;
    case -10: case -11: case -12: {
        const float raw=p[code==-12?1:0], b=.1f+softplus(raw), db=sigmoid(raw);
        if(code==-10) {
            const float s=sigmoid(b*x), q=s*(1-s);
            r.value=x*s; r.dx=s+b*x*q; r.dp[0]=x*x*q*db;
        } else if(code==-11) {
            const float s=sigmoid(b*x);
            r.value=softplus(b*x)/b; r.dx=s; r.dp[0]=(x*s-r.value)*db/b;
        } else {
            const float t=std::tanh(b*x), q=1-t*t;
            r.value=p[0]*t; r.dx=p[0]*b*q; r.dp[0]=t; r.dp[1]=p[0]*x*q*db;
        }
        break;
    }
    case -13: {
        const float a=std::abs(p[2]), d=1+a*x*x;
        r.value=(p[0]*x+p[1])/d; r.dx=(p[0]-r.value*2*a*x)/d;
        r.dp[0]=x/d; r.dp[1]=1/d; r.dp[2]=-r.value*((p[2]>0)-(p[2]<0))*x*x/d;
        break;
    }
    case -14:
        r.value=x; r.dx=1;
        for(int j=0;j<5;++j) {
            const float t=x-float(j-2);
            r.dp[j]=std::max(t,0.f); r.value+=p[j]*r.dp[j];
            if(t>0) r.dx+=p[j];
        }
        break;
    }
    return r;
}
}
