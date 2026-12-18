
import numpy as np
import pandas as pd
import pickle
import time

from numba import njit, prange
from data import new_df as df
from scipy.stats import norm
import os


@njit
def stock_price(S0,r,q,sigma_yearly,T_N,sim,t,experiment,mu):
    dt=T_N/t
    Z=np.random.standard_normal((sim,t,experiment)).astype(np.float32)+mu/np.sqrt(t)
    log_returns=(r-q-0.5*sigma_yearly**2)*dt+sigma_yearly*np.sqrt(dt)*Z
    x=np.zeros_like(log_returns)
    for i in range(t):
       if i!=0:
        x[:,i,:]=x[:,i-1,:]+log_returns[:,i,:]
       else:
        x[:,i,:]=log_returns[:,i,:]
        
       
    S=S0*np.exp(x) 
        
    return S,Z

@njit
def Radon_ratio(Z,kind='VMC',mu=0):
    if kind=='VMC' or mu==0:
        return np.ones_like(Z)
    inter=-(mu*Z/np.sqrt(Z.shape[1]))+mu**2/(2*Z.shape[1])
    LR=np.zeros_like(Z)
    for i in range(inter.shape[1]):
        if i==0:
            LR[:,i,:]+=inter[:,i,:]
        else:
            LR[:,i,:]=LR[:,i-1]+inter[:,i,:]
    return np.exp(LR)

@njit
def Radon_ratio2(Z,kind='VMC',mu=0):
    if kind=='VMC' or mu==0:
        return np.ones_like(Z)
    inter=-(mu*Z/np.sqrt(Z.shape[1]))+mu**2/(2*Z.shape[1])
    LR=np.zeros_like(Z)
    for i in range(inter.shape[1]):
        if i==0:
            LR[:,i]+=inter[:,i]
        else:
            LR[:,i]=LR[:,i-1]+inter[:,i]
    return np.exp(LR)






@njit
def european_MC(S0,S,moneyness,LR):  
    strike=S0*moneyness
    terminal_price=S[:,-1,:]
    terminal_payout=np.maximum(terminal_price[:,:,None]-strike[None,None,:],0)
    RN_ratio=LR[:,-1,:]
    payout=terminal_payout*RN_ratio[:,:,None]
    return payout
    
 
def discount(X,r,T):
    return X*np.exp(-r*T)

@njit
def BS(S0,r,q,sigma_yearly,T_N,moneyness):
    K=S0*moneyness
    d1=(-np.log(moneyness)+(r-q+0.5*sigma_yearly**2)*T_N)/(sigma_yearly*np.sqrt(T_N))
    d2=d1-np.sqrt(T_N)*sigma_yearly
    c=(
        S0 * np.exp(-q * T_N) * norm.cdf(d1)
        - K * np.exp(-r * T_N) * norm.cdf(d2)
    )
    return c
    

@njit
def CRR(S0,r,div,sigma_yearly,T_N,t,moneyness):
    dt=T_N/t
    u=np.exp(sigma_yearly*np.sqrt(dt))
    d=1/u
    p=(np.exp((r-div)*dt)-d)/(u-d)
    q=1-p
    CRR_matrix=np.zeros((t+1,t+1))
    CRR_matrix[0,0]=1
    for i in range(t+1):
        for j in range(i,t+1):
            if j!=0:
                CRR_matrix[i,j] = u**(j-i)*d**i
    price_matrix=S0*CRR_matrix
    intrinsic_mat=np.maximum(moneyness[None,None,:]*S0-price_matrix[:,:,None],0) #Intinsic Value
        
    continuation_mat=np.zeros_like(intrinsic_mat) 
    payout_mat=np.zeros_like(intrinsic_mat)
    truth_mat=np.zeros_like((intrinsic_mat),dtype=np.int8)
    probab_mat=np.zeros_like(intrinsic_mat)
    
    continuation_mat[:,-1,:]=intrinsic_mat[:,-1,:]
    payout_mat[:,-1,:]=intrinsic_mat[:,-1,:]
    probab_mat[0,0,:]=1
    dis_factor=np.exp(-r*dt)
    
    for i in range(t-1,-1,-1):
        continuation_mat[:i+1,i,:]=dis_factor*(p*payout_mat[:i+1,i+1,:]+q*payout_mat[1:i+2,i+1,:])
        payout_mat[:i+1,i,:]=np.maximum(continuation_mat[:i+1,i,:],intrinsic_mat[:i+1,i,:])
        
    truth_mat=np.where(continuation_mat<=intrinsic_mat,1,0)
    
    for i in range(t):
        mask=truth_mat[:i+1,i,:]==0
        current_probab=probab_mat[:i+1,i,:]
        
        probab_mat[:i+1,i+1,:]+=np.where(mask,p*current_probab,0)
        probab_mat[1:i+2,i+1,:]+=np.where(mask,q*current_probab,0)
        
    discounting_arr=dis_factor**np.arange(t+1)
    
    final_payout=payout_mat*discounting_arr[None,:,None]*truth_mat*probab_mat
    payout_arr=[]
    
    for i in range(len(moneyness)):
        payout_arr.append(final_payout[:,:,i].sum())

    return np.array(payout_arr) 

# @njit
# def LSM(S0,r,q,sigma_yearly,T_N,sim,t,experiment,
#         moneyness,kind,mu):

#     strike = moneyness*S0
#     dt = T_N/t

#     S,Z = stock_price(
#         S0,r,q,sigma_yearly,T_N,sim,t,experiment,mu
#     )

#     LR = Radon_ratio(Z,kind,mu)

#     prices = np.zeros((len(strike),experiment))

#     for k in range(len(strike)):

#         K = strike[k]

#         intrinsic_mat = np.maximum(K-S,0)

#         # Initialize terminal cash flows
#         cashflow = intrinsic_mat[:,-1,:].copy()

#         # Last index is maturity
#         exercise_time = np.full(
#             (sim,experiment),t-1
#         )

#         X = np.empty((sim,3))
#         X[:,0] = 1.0

#         # Backward induction
#         for i in range(t-2,-1,-1):
#             for j in range(experiment):
                
#                 X[:,1] = S[:,i,j]
#                 X[:,2] = S[:,i,j]**2

#                 # Discount future cash flow to current time
#                 tau = exercise_time[:,j]

#                 Y = (
#                     np.exp(-r*(tau-i)*dt)
#                     * cashflow[:,j]
#                 )

#                 # ITM paths only
#                 mask = S[:,i,j] < K

#                 X_j = X[mask,:]

#                 Y_j = Y[mask]

#                 # Future likelihood ratio
#                 w = np.empty(sim)

#                 for m in range(sim):
#                     w[m] = LR[m,tau[m],j] / LR[m,i,j]

#                 # Adjust regression target for IS
#                 Y_j = Y_j*w[mask]

#                 if X_j.shape[0] >= 3:

#                     beta = np.linalg.lstsq(
#                         X_j,Y_j,rcond=-1.0
#                     )[0]

#                     # Predict continuation for all paths
#                     X_all = np.empty((sim,3))
#                     X_all[:,0] = 1.0
#                     X_all[:,1] = S[:,i,j]
#                     X_all[:,2] = S[:,i,j]**2

#                     C = X_all @ beta

#                 else:
#                     C = np.zeros(sim)

#                 # Exercise only when ITM and exercise is optimal
#                 mask2 = (
#                     (intrinsic_mat[:,i,j] > 0)
#                     & (intrinsic_mat[:,i,j] > C)
#                 )

#                 cashflow[:,j] = np.where(
#                     mask2,
#                     intrinsic_mat[:,i,j],
#                     cashflow[:,j]
#                 )

#                 exercise_time[:,j] = np.where(
#                     mask2,i,exercise_time[:,j]
#                 )

#         # Final discounted, likelihood-weighted payoff
#         tau = exercise_time

#         LR_tau = np.empty((sim,experiment))

#         for m in range(sim):
#             for j in range(experiment):
#                 LR_tau[m,j] = LR[m,tau[m,j],j]

#         final_payoff = (
#             np.exp(-r*(tau+1)*dt)
#             * LR_tau
#             * cashflow
#         )

#         C0 = np.zeros(experiment)

#         for j in range(experiment):
#             total = 0.0

#             for m in range(sim):
#                 total += final_payoff[m,j]

#             C0[j] = total/sim

#         # Immediate exercise at time zero
#         H0 = max(K-S0,0)

#         prices[k,:] = np.maximum(H0,C0)

#     return prices
        
        
@njit
def LSM(S0,r,q,sigma_yearly,T_N,sim,t,moneyness,kind,mu):
    K=moneyness*S0
    dt=T_N/t
    S,Z=stock_price(S0,r,q,sigma_yearly,T_N,sim,t,1,mu)
    S_flat=S.reshape((sim,t))
    Z_flat=Z.reshape((sim,t))
    LR=Radon_ratio2(Z_flat,kind,mu)

    for k in K:
        intrinsic_mat=np.maximum(k-S_flat,0)
        continuation_mat=np.zeros_like(S_flat)
        continuation_mat[:,-1]=intrinsic_mat[:,-1]
        price_mat=np.zeros_like(S_flat)
        price_mat[:,-1]=intrinsic_mat[:,-1]
        discount_array=np.full(shape=(sim),fill_value=t-1)

        for i in range(t-2,-1,-1):
            mask=S_flat[:,i]<k
            idx=np.arange(sim)[mask]
            tau=discount_array[mask]
            y=(
                np.exp(-r*(tau-i)*dt)
                * (LR[idx,tau]/LR[idx,i])
                * intrinsic_mat[idx,tau]
            )
            X=np.column_stack((
                np.ones(mask.sum()),
                S_flat[mask,i],
                S_flat[mask,i]**2
            ))
            X_all=np.column_stack((
                np.ones(sim),
                S_flat[:,i],
                S_flat[:,i]**2
            ))

            betas=np.linalg.lstsq(X,y,rcond=None)[0]
            continuation_mat[:,i]=X_all@betas
            price_mat[:,i]=np.maximum(continuation_mat[:,i],intrinsic_mat[:,i])
            exercise=continuation_mat[:,i]<intrinsic_mat[:,i]
            discount_array=np.where(exercise,i,discount_array)

        idx=np.arange(sim)
        tau=discount_array

        C0=np.mean(
            np.exp(-r*(tau+1)*dt)
            * LR[idx,tau]
            * intrinsic_mat[idx,tau]
        )

        H0=max(k-S0,0)
        P0=max(H0,C0)

        intrinsic_mat=np.column_stack((
            np.full(sim,H0),intrinsic_mat
        ))

        continuation_mat=np.column_stack((
            np.full(sim,C0),continuation_mat
        ))

        price_mat=np.column_stack((
            np.full(sim,P0),price_mat
        ))
        
            
            
            

            
        
        
        
         
            
# @njit(parallel=True)
# def CRR(S0,moneyness,T_N,t,r,p):
#     dt=T_N/t
#     q=1-p
#     price_matrix=np.zeroes((t+1,t+1))
#     price_matrix[0,0]=S0
#     for i in range(1,t+2):
#         for j in range(i,t+2):
#             price_matrix[i,j]=
#     intrinsic_mat=np.maximum(moneyness[None,None,:]*S0-price_matrix[:,:,None],0) #Intinsic Value
    
#     continuation_mat=np.zeros_like(intrinsic_mat) 
#     payout_mat=np.zeros_like(intrinsic_mat)
#     truth_mat=np.zeros_like((intrinsic_mat),dtype=np.int8)
#     probab_mat=np.zeros_like(intrinsic_mat)
    
#     continuation_mat[:,-1,:]=intrinsic_mat[:,-1,:]
#     payout_mat[:,-1,:]=intrinsic_mat[:,-1,:]
#     probab_mat[0,0,:]=1
#     dis_factor=np.exp(-r*dt)
    
#     for i in range(t-1,-1,-1):
#         continuation_mat[:i+1,i,:]=dis_factor*(p*payout_mat[:i+1,i+1,:]+q*payout_mat[1:i+2,i+1,:])
#         payout_mat[:i+1,i,:]=np.maximum(continuation_mat[:i+1,i,:],intrinsic_mat[:i+1,i,:])
        
#     truth_mat=np.where(continuation_mat<=intrinsic_mat,1,0)
    
#     for i in range(t):
#         mask=truth_mat[:i+1,i,:]==0
#         current_probab=probab_mat[:i+1,i,:]
        
#         probab_mat[:i+1,i+1,:]+=np.where(mask,p*current_probab,0)
#         probab_mat[1:i+2,i+1,:]+=np.where(mask,q*current_probab,0)
        
#     discounting_arr=dis_factor**np.arange(t+1)
    
#     final_payout=payout_mat*discounting_arr[None,:,None]*truth_mat
#     payout_arr=[]
    
#     for i in prange(len(moneyness)):
#         payout_arr.append(final_payout[:,:,i].sum())

#     return np.array(payout_arr)        
        
    
# @njit
# def LSM(S0,r,q,sigma_yearly,T_N,sim,t,experiment,moneyness,kind,mu):

#     strike = moneyness*S0
#     dt = T_N/t

#     S,Z = stock_price(
#         S0,r,q,sigma_yearly,T_N,sim,t,experiment,mu
#     )

#     LR = Radon_ratio(Z,kind,mu)

#     for K in strike:

#         intrinsic_mat = np.maximum(K-S,0)
#         price_mat = np.zeros_like(intrinsic_mat)
#         cont_mat = np.zeros_like(intrinsic_mat)
#         truth_mat = np.zeros_like(intrinsic_mat)

#         truth_mat[:,-1,:] = 1
#         price_mat[:,-1,:] = intrinsic_mat[:,-1,:]
#         cont_mat[:,-1,:] = intrinsic_mat[:,-1,:]

#         exercise_time = np.full(
#             (S.shape[0],S.shape[2]),t
#         )

#         X = np.empty((sim,experiment,3))
#         X[:,:,0] = np.ones((sim,experiment))

#         # Backward induction
#         for i in range(t-1,0,-1):

#             Y = np.exp(
#                 -(exercise_time-i)*r*dt
#             ) * price_mat[
#                 np.arange(sim)[:,None],
#                 exercise_time,
#                 np.arange(experiment)[None,:]
#             ]

#             X[:,:,1] = S[:,i,:]
#             X[:,:,2] = np.power(S[:,i,:],2)

#             for j in range(experiment):

#                 # In-the-money paths
#                 mask = S[:,i,j] < K

#                 X_j = X[mask,j,:]
#                 Y_j = Y[mask,j]

#                 # Future LR from current time to exercise time
#                 tau = exercise_time[:,j]

#                 w = (
#                     LR[np.arange(sim),tau-1,j]
#                     / LR[:,i-1,j]
#                 )

#                 w_j = w[mask]

#                 # Weighted least squares
#                 sqrt_w = np.sqrt(w_j)

#                 beta = np.linalg.lstsq(
#                     X_j*sqrt_w[:,None],
#                     Y_j*sqrt_w,
#                     rcond=None
#                 )[0]

#                 # Continuation value
#                 C = X[:,j,:] @ beta

#                 cont_mat[:,i,j] = C

#                 price_mat[:,i,j] = np.maximum(
#                     cont_mat[:,i,j],
#                     intrinsic_mat[:,i,j]
#                 )

#                 # Exercise decision
#                 truth_mat[:,i,j] = np.where(
#                     (intrinsic_mat[:,i,j] > 0) &
#                     (intrinsic_mat[:,i,j] > cont_mat[:,i,j]),
#                     1,0
#                 )

#                 mask2 = (
#                     (intrinsic_mat[:,i,j] > 0) &
#                     (intrinsic_mat[:,i,j] > cont_mat[:,i,j])
#                 )

#                 exercise_time[:,j] = np.where(
#                     mask2,i,exercise_time[:,j]
#                 )

#         # Final importance-sampled pricing
#         tau = exercise_time

#         payoff_tau = intrinsic_mat[
#             np.arange(sim)[:,None],
#             tau,
#             np.arange(experiment)[None,:]
#         ]

#         LR_tau = LR[
#             np.arange(sim)[:,None],
#             tau-1,
#             np.arange(experiment)[None,:]
#         ]

#         weighted_payoff = (
#             np.exp(-r*tau*dt)
#             * LR_tau
#             * payoff_tau
#         )

#         C0 = np.mean(weighted_payoff,axis=0)

#         # Compare continuation with immediate exercise
#         H0 = max(K-S0,0)

#         price_mat[:,0,:] = np.maximum(H0,C0)

#     return price_mat
        
    
    
X=df[df['T']==df['T'].max()].iloc[0,:]


# VMC=LSM(X['underlying_close_x'],X['r'],0,X['rolling_sigma'],X['T'],250_000,1_000,1,
#         np.array([1.2,1,0.8,0.6,0.4]),'VMC',0)
# print(VMC)




# VMC 
# start_VMC=time.time()
# S_VMC,Z_VMC=stock_price(X['underlying_close_x'],X['r'],0,X['rolling_sigma'],X['T'],
#             250000,252,25,0)
# Radon_ratio_VMC=Radon_ratio(Z_VMC,'VMC')
# price_VMC=european_MC(X['underlying_close_x'],S_VMC,np.array([1,1.2,1.4,1.6,1.8]),Radon_ratio_VMC)

# VMC_mean=price_VMC.mean(axis=0).mean(axis=0)
# VMC_SE=price_VMC.mean(axis=0).std(axis=0)/np.sqrt(25)
# end_VMC=time.time()-start_VMC

# Importance Sampling

# means_list=[]
# se_list=[]
# mu_list=[]
# start_IS=time.time()

# S_IS,Z_IS=stock_price(X['underlying_close_x'],X['r'],0,X['rolling_sigma'],X['T'],
#             100000,252,25,25/np.sqrt(252))
# Radon_ratio_IS=Radon_ratio(Z_IS,'not VMC',25/np.sqrt(252))
# price_IS=european_MC(X['underlying_close_x'],S_IS,np.array([1,1.2,1.4,1.6,1.8]),Radon_ratio_IS)
# means_list.append(np.round(price_IS.mean(axis=0).mean(axis=0),4))
# se_list.append(np.round(price_IS.mean(axis=0).std(ddof=1,axis=0)/np.sqrt(25),4))
# mu_list.append(25/np.sqrt(252))
# end_IS=time.time()-start_IS
# moneyness=np.array([1,1.2,1.4,1.6,1.8])

# Black-Scholes benchmark price
 
# c=BS(X['underlying_close_x'],X['r'],0,X['rolling_sigma'],X['T'],moneyness)
   

# optimal_index=np.argmin(np.array(se_list),axis=0)
# print(discount(np.array(means_list)[optimal_index,np.arange(5)],X['r'],X['T']),discount(VMC_mean,X['r'],X['T']),c)      
# print(discount(np.array(se_list)[optimal_index,np.arange(5)],X['r'],X['T']),discount(VMC_SE,X['r'],X['T']))    

# discounted_mean_IS=discount(np.min(np.array(means_list).T,axis=1),X['r'],X['T'])
# discounted_se_IS=discount(np.min(np.array(se_list).T,axis=1),X['r'],X['T'])
# discounted_mean_VMC=discount(VMC_mean,X['r'],X['T'])
# discounted_se_VMC=discount(VMC_SE,X['r'],X['T'])

# print(f'[{discounted_mean_IS-1.96*discounted_se_IS},{discounted_mean_IS+1.96*discounted_se_IS}]')
# print(f'[{discounted_mean_VMC-1.96*discounted_se_VMC},{discounted_mean_VMC+1.96*discounted_se_VMC}]')
# print(c,end_VMC,end_IS)

# folder = 'Monte_Carlo_Results'
# os.makedirs(folder, exist_ok=True)
# np.save(os.path.join(folder,'VMC_price.npy'),discounted_mean_VMC)
# np.save(os.path.join(folder,'IS_price.npy'),discounted_mean_IS)
# np.save(os.path.join(folder,'IS_SE.npy'),discounted_se_IS)
# np.save(os.path.join(folder,'VMC_SE.npy'),discounted_se_VMC)
# np.save(os.path.join(folder,'BS_price.npy'),c)
# np.save(os.path.join(folder,'end_VMC.npy'),end_VMC)
# np.save(os.path.join(folder,'end_IS.npy'),end_IS)


S0 = 3896.84
r = 0.040473
div = 0.0
sigma_yearly = 0.2283
T_N = 1.027397
t = 1000
sim = 10_000
experiment = 1
mus=[0,-25.5]
moneyness = np.array([0.6,0.4])



tree=CRR(S0,r,div,sigma_yearly,T_N,t,moneyness)
print(tree)