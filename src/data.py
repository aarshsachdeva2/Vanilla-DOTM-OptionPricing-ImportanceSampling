import pickle
import pandas as pd
import numpy as np

data=pd.read_pickle("../option_data.pkl")
rates=pd.read_pickle("../interest_rates.pkl")
spx_df=data[
    (data["underlying"] == "SPXW") &
    (data["type"] == "call") &
    (data["style"] == "E") &
    (data["iv_flag"] <= 1)
].copy()
pd.set_option("display.max_columns", None)
df=spx_df[['expiration','quote_date','underlying_close']].drop_duplicates().reset_index(drop=True)
df['T']=((pd.to_datetime(df.expiration)-pd.to_datetime(df.quote_date)).dt.days/365)



data=pd.merge(df,
              rates.loc[[x for x in np.unique(df.quote_date) if x in rates.index]].reset_index(),
              left_on="quote_date",
              right_on='observation_date',
              how="right").drop(columns=['observation_date'])



tenors=np.array([0,1/12,3/12,1/2,1,2])
diff=np.array([1/12,2/12,3/12,1/2,1])
DGS=['DGS0MO','DGS1MO','DGS3MO','DGS6MO','DGS1','DGS2']
data['i']=data["T"].apply(lambda T:np.searchsorted(tenors,T,side="right"))
data.reset_index(inplace=True)
data['first_r']=data.i.apply(lambda L:DGS[L-1])
data['final_r']=data.i.apply(lambda L:DGS[L])
data['DGS0MO']=0
data['first']=data.apply(lambda row:data.loc[row['index'],row.first_r],axis=1)
data['final']=data.apply(lambda row:data.loc[row['index'],row.final_r],axis=1)
data["a"] = data.apply(
    lambda row: row['final'] - row['first'],axis=1)
data["c"]=data.apply(
    lambda row: row['T'] - tenors[int(row['i'])-1],axis=1)
data["b"]=data.apply(
    lambda row: diff[row['i']-1],axis=1)
data["r"]=data.apply(lambda row:row['first']+(row['c']*row['a']/row['b']),axis=1)/100

vol_df=data[['quote_date','underlying_close']].drop_duplicates().reset_index(drop=True)
vol_df['underlying_shift_close']=vol_df.underlying_close.shift(1)
vol_df.dropna(inplace=True)
vol_df['log_return']=np.log(vol_df.underlying_close)-np.log(vol_df.underlying_shift_close)
vol_df['rolling_sigma']=vol_df.log_return.rolling(window=30).std()*np.sqrt(252)
new_df=pd.merge(left=data,right=vol_df,how='right',on='quote_date')
new_df=new_df[[ 'expiration', 'quote_date', 'underlying_close_x', 'T', 'r','rolling_sigma']].dropna().reset_index(drop=True)

"""
S_T=S_0*exp((r-q-(sig^2/2))T+sig*(T^0.5)Z)
"""

