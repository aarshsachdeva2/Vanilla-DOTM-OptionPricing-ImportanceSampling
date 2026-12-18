import pandas as pd
import pickle

interest_rates = pd.DataFrame()

for i in ['DGS1MO', 'DGS3MO', 'DGS6MO', 'DGS1', 'DGS2']:

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}"

    rates = pd.read_csv(url)
    rates=rates.set_index("observation_date")
    interest_rates=pd.concat([interest_rates,rates],axis=1)
    
interest_rates.to_pickle("interest_rates.pkl")

    
