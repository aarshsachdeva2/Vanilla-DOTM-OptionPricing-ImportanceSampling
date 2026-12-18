import numpy as np
import pandas as pd
from numba import njit


def stock_price(S0,r,q,sigma_yearly,T_N,sim,t,mu):
    dt=T_N/t #Number of time steps
    Z=np.random.standard_normal((sim,t)).astype(np.float32)+mu/np.sqrt(t)
    drift_term=(r-q-sigma_yearly**2/2)*dt
    diffusion_term=sigma_yearly*np.sqrt(dt)*Z
    log_mat=drift_term+diffusion_term
    inter_mat=np.zeros_like(log_mat)
    inter_mat[:,0]=log_mat[:,0]
    for i in range(1,log_mat.shape[1]):
        inter_mat[:,i]=inter_mat[:,i-1]+log_mat[:,i]
    
    S_mat=np.column_stack((np.full(sim,S0),S0*np.exp(inter_mat)))
    
    return Z,S_mat

def Likelihood_ratio(Z,t,mu):
    
    if mu==0:
        return np.ones_like(Z)
    
    term_1=-(mu*Z)/np.sqrt(t)
    term_2=np.full(Z.shape,mu**2/(2*t))
    sum_term=term_1+term_2
    
    for i in range(1,sum_term.shape[1]):
        sum_term[:,i]+=sum_term[:,i-1]
        
    LR=np.exp(sum_term)
    
    return LR


def LSM(S_mat,LR,T_N,t,moneyness,S0,r,sim):
    dt=T_N/t
    K=S0*moneyness
    prices=np.zeros(len(K))

    for n,k in enumerate(K):
        intrinsic_matrix=np.maximum(k-S_mat,0)
        continuation_matrix=np.zeros_like(S_mat)
        price_matrix=np.zeros_like(S_mat)
        continuation_matrix[:,-1]=intrinsic_matrix[:,-1]
        price_matrix[:,-1]=intrinsic_matrix[:,-1]
        truth_matrix=np.zeros_like(S_mat)
        truth_matrix[:,-1]=1

        for i in range(t-1,0,-1):

            # CHANGE 1: Find the currently selected future exercise time
            tau=np.argmax(truth_matrix,axis=1)

            # CHANGE 2: Include discounting and the likelihood-ratio adjustment
            idx=np.arange(sim)
            y=(
                np.exp(-r*(tau-i)*dt)
                *(LR[idx,tau-1]/LR[idx,i-1])
                *intrinsic_matrix[idx,tau]
            )

            # CHANGE 3: Use S_mat, not S, and restrict regression to ITM paths
            X=np.column_stack((
                np.ones(sim),
                S_mat[:,i]/k,
                (S_mat[:,i]/k)**2
            ))
            mask=S_mat[:,i]<k

            # CHANGE 4: Fit regression using only ITM paths
            betas=np.linalg.lstsq(X[mask,:],y[mask],rcond=None)[0]
            continuation_matrix[:,i]=X@betas
            price_matrix[:,i]=np.maximum(
                intrinsic_matrix[:,i],
                continuation_matrix[:,i]
            )

            # CHANGE 5: Update the exercise marker only for ITM paths
            exercise=(intrinsic_matrix[:,i]>continuation_matrix[:,i]) & mask
            truth_matrix[:,i]=exercise.astype(np.float64)

        # CHANGE 6: Calculate the time-zero continuation value
        tau=np.argmax(truth_matrix,axis=1)
        idx=np.arange(sim)

        C0=np.mean(
            np.exp(-r*tau*dt)
            *LR[idx,tau-1]
            *intrinsic_matrix[idx,tau]
        )

        H0=max(k-S0,0)
        P0=max(H0,C0)

        prices[n]=P0

    return prices
            
    
    













# def LSM(S_mat,LR,T_N,t,moneyness,S0,r,sim):
#     dt=T_N/t
#     K=S0*moneyness
#     prices=np.zeros(len(K))

#     for n,k in enumerate(K):
#         intrinsic_mat=np.maximum(k-S_mat,0)
#         price_mat=np.zeros_like(intrinsic_mat)
#         continuation_mat=np.zeros_like(intrinsic_mat)
#         price_mat[:,-1]=intrinsic_mat[:,-1]
#         continuation_mat[:,-1]=intrinsic_mat[:,-1]
#         discount_array=np.full(sim,t)

#         for i in range(t-1,0,-1):
#             mask=S_mat[:,i]<k
#             idx=np.where(mask)[0]
#             tau=discount_array[idx]

#             y=np.empty(len(idx))

#             for j in range(len(idx)):
#                 path=idx[j]
#                 exercise_time=tau[j]

#                 y[j]=(
#                     np.exp(-r*(exercise_time-i)*dt)
#                     *(LR[path,exercise_time-1]/LR[path,i-1])
#                     *intrinsic_mat[path,exercise_time]
#                 )

#             X=np.column_stack((
#                 np.ones(len(idx)),
#                 S_mat[idx,i],
#                 S_mat[idx,i]**2
#             ))

#             X_full=np.column_stack((
#                 np.ones(sim),
#                 S_mat[:,i],
#                 S_mat[:,i]**2
#             ))
#             print(betas,y,X_full,X)
#             if len(idx)>=3:
#                 betas=np.linalg.lstsq(X,y,rcond=-1)[0]
#                 continuation_mat[:,i]=X_full@betas

#             price_mat[:,i]=np.maximum(
#                 continuation_mat[:,i],intrinsic_mat[:,i]
#             )

#             exercise=continuation_mat[:,i]<intrinsic_mat[:,i]
#             discount_array=np.where(exercise,i,discount_array)

#         C0=0.0

#         for j in range(sim):
#             tau=discount_array[j]
#             C0+=(
#                 np.exp(-r*tau*dt)
#                 *LR[j,tau-1]
#                 *intrinsic_mat[j,tau]
#             )
#         break
#         # C0=C0/sim

#         # H0=max(k-S0,0)
#         # P0=max(H0,C0)

#         # intrinsic_mat[:,0]=H0
#         # continuation_mat[:,0]=C0
#         # price_mat[:,0]=P0

#         # prices[n]=P0

#     return prices




S0 = 3896.84
r = 0.040473
q = 0.0
sigma_yearly = 0.2283
T_N = 1.027397
t = 100
sim = 10_000
experiment = 1
mus=[0,-25.5]
moneyness = np.array([0.6])


price=[]
for mu in mus:
    for i in range(1000):

        Z,S=stock_price(S0,r,q,sigma_yearly,T_N,sim,t,mu/10)
        LR=Likelihood_ratio(Z,t,mu/10)
        prices=LSM(S,LR,T_N,t,moneyness,S0,r,sim)
        price.append(prices)
    print(mu)
    print(np.array(price).mean(axis=0))
    print(np.array(price).mean(axis=0)+1.96*np.array(price).std(axis=0)/10)
    print(np.array(price).mean(axis=0)-1.96*np.array(price).std(axis=0)/10)

print('------------------')

# for mu in range(0,21,4):
#     for i in range(100):
#         Z,S=stock_price(S0,r,q,sigma_yearly,T_N,sim,t,mu/10)
#         LR=Likelihood_ratio(Z,t,mu)
#         prices=LSM(S,LR,T_N,t,moneyness,S0,r,sim)
#         price.append(prices)
#     print(mu)
#     print(np.array(price).mean(axis=0))
#     print(np.array(price).mean(axis=0)+1.96*np.array(price).std(axis=0)/10)
#     print(np.array(price).mean(axis=0)-1.96*np.array(price).std(axis=0)/10)

# print('----------------------')
