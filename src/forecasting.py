"""Original base_prophet function, extracted without numerical changes."""
import pandas as pd
from prophet import Prophet

def base_prophet(df, num_train):
    print("== START BASE_FORECAST ==")

    df_base = []
    for _, df_i in df.items():
        # prepare data
        df_i = df_i.reset_index()
        df_i.columns = ["ds", "y"]
        df_i_train = df_i.iloc[:num_train]

        # forecast
        model = Prophet()
        model.fit(df_i_train)
        df_i_base = model.predict(df_i)
        df_base += [df_i_base.yhat]

    # convert to DataFrame
    df_base = pd.concat(df_base, axis=1)
    df_base.index = df.index
    df_base.columns = df.columns

    print("== END BASE_FORECAST ==")

    return df_base
