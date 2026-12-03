"""Loads and reshapes the IRI panel (data/cat.csv) into {X, y, id, cat, period} arrays;
attach_macro_series() joins the observed macro series; standardize_features().
"""
import numpy as np
import pandas as pd

def standardize_features(data, n_brands_per_cat):
    X = data["X"]
    n_feats = X.shape[2]
    n_cats = len(n_brands_per_cat)
    X_standardized = np.zeros_like(X)
    for i in range(n_cats):
        cat_start = np.sum(n_brands_per_cat[:i])
        cat_end = np.sum(n_brands_per_cat[:i + 1])
        for k in range(n_feats):
            cat_mean = np.mean(X[data['cat'] == i, cat_start:cat_end, k])
            cat_std = np.std(X[data['cat'] == i, cat_start:cat_end, k])
            X_standardized[data['cat'] == i, cat_start:cat_end, k] = (X[data['cat'] == i, cat_start:cat_end, k] - cat_mean) / cat_std
    return X_standardized


# For IRI data
# `cat_subset` and `n_brands_per_cat` (if both specified) should be corresponding
def process_iri(path, features = ["price", "promotion"], n_brands_per_cat="auto", n_people=None, cat_subset=None):
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower()
    df = df.rename(columns={
        "category_id": "category", 
        "id": "simple_panid", 
        "sub_id": "y"
    })

    # Remove rows where the composite brand 0 was chosen:
    df = df[df["y"] != 0]

    # Convert one-index to zero-index
    df["category"] -= 1
    df["simple_panid"] -= 1
    df["quarter"] -= 1
    df["y"] -= 1

    # Limit to the first `n_people` households (if specified). Ids are zero-indexed here, so the first
    # n_people households are ids 0..n_people-1; searchsorted(n_people) is the first row past them. (The
    # original code searched for n_people + 1 and so kept n_people + 1 households.) The paper's fits use all
    # households (n_people=None), so no number in the paper depends on this.
    df = df.sort_values(by="simple_panid")
    if n_people is not None:
        i = np.searchsorted(df["simple_panid"], n_people)
        df = df[:i]

    if cat_subset is not None:
        # Limit to `cat_subset` categories
        df = df[df["category"].isin(cat_subset)]
        n_cats = len(cat_subset)
    else:
        # Assume `df['category']` contains unique values {0,1,...,`n_cats` - 1}
        n_cats = 1 + df["category"].max()
        cat_subset = list(range(n_cats))
    
    # Infer `n_brands_per_cat` if needed
    if isinstance(n_brands_per_cat, str) and n_brands_per_cat == "auto":
        old_brand_labels = []
        n_brands_per_cat = []
        for c in cat_subset:
            idx = df["category"] == c
            u = np.sort(df.loc[idx, "y"].unique())
            old_brand_labels.append(u)
            n_brands_per_cat.append(len(u))
            # Convert brands to the form {0, 1, 2, ...,} if not already done
            if not np.array_equal(u, np.arange(len(u))):
                brand_mapping = {b: i for i, b in enumerate(u)}
                df.loc[idx, "y"] = df.loc[idx, "y"].map(brand_mapping)
        n_brands_per_cat = np.array(n_brands_per_cat)
    else:
        old_brand_labels = [list(range(i)) for i in n_brands_per_cat]
    
    # Process features into an X array:
    feat_cols = [f"{str(x)}{i + 1}" for x in features for i in range(1 + df["y"].max())]
    n_feats = len(features)
    X_df = df[["category"] + feat_cols].copy()

    for i, c in enumerate(cat_subset):  # Iterate over categories
        for j in range(n_brands_per_cat[i]):  # Iterate over brands
            for feat in features:  # Iterate over features
                col_name = f"{feat}{c}-{j}"
                original_col = f"{feat}{1 + old_brand_labels[i][j]}"
                X_df[col_name] = np.where(X_df["category"] == c, X_df[original_col], 0)

    # Drop the original price and promo columns as they are now redundant
    X_df.drop(columns=feat_cols, inplace=True)

    # Setup data variables
    X = X_df.to_numpy()[:, 1:]  # Drop the category column for feature array

    # Reshape X to be [n_observations, n_brands_total, n_feats]
    n_brands_total = sum(n_brands_per_cat)
    X = X.reshape(-1, n_brands_total, n_feats)

    # Setup other data variables
    y = df["y"].to_numpy()
    id = df["simple_panid"].to_numpy()
    period = df["quarter"].to_numpy()
    cat = df["category"].to_numpy()

    data = {"X": X, "id": id, "cat": cat, "period": period, "y": y}

    return (data, n_brands_per_cat)

# For ME data
# `cat_subset` and `n_brands_per_cat` (if both specified) should be corresponding
def process_me(path, features = ["price", "promotion"], n_brands_per_cat="auto", n_people=None, cat_subset=None):
    #reuse process_iri
    return process_iri(path, features, n_brands_per_cat, n_people, cat_subset)

# Parent function that calls process method for specified data_source
def process(
        path, 
        features = ["price", "promotion"], 
        n_brands_per_cat="auto", 
        n_people=None, 
        cat_subset=None, 
        data_source="iri", 
        standardize=False
    ):
    if data_source == "iri":
        data = process_iri(path, features, n_brands_per_cat, n_people, cat_subset)
    elif data_source == "me":
        data = process_me(path, features, n_brands_per_cat, n_people, cat_subset)
    else:
        raise ValueError("Dataset is not IRI or ME")

    if standardize:
        data[0]['X'] = standardize_features(data[0], data[1])
    
    return data

#attach a single macro time series from a separate csv file
def attach_macro_series(data, 
                        macro_csv_path, 
                        macro_names, 
                        standardize_macro, 
                        quarter_col = "quarter",
                        zero_indexed = "auto"):
    mdf = pd.read_csv(macro_csv_path)
    macro_names = [m.lower() for m in macro_names]

    for m in macro_names:
        if m not in mdf.columns:
            raise ValueError(f"Column '{m}' not found in {macro_csv_path}")

    #sort
    mdf = (
        mdf[[quarter_col] + macro_names]
        .sort_values(quarter_col)
    )

    #make quarters 0-based; zero_indexed: True (already 0-based), False (1-based), or "auto" (heuristic)
    q = mdf[quarter_col].to_numpy()
    if zero_indexed == "auto":
        zero_indexed = not (q.min() == 1 or q.max() >= 1 + np.unique(q).size)
    if not zero_indexed:
        mdf[quarter_col] = mdf[quarter_col] - 1
   
    #align macro length to purchase data's number of periods
    T = int(data["period"].max() + 1)
    mdf = (
        mdf.set_index(quarter_col).reindex(range(T))
    )
    if mdf.isna().values.any():
        missing = list(np.where(mdf.isna().any(axis = 1))[0])
        raise ValueError(
            f"Macro series missing quarters {missing})."
            )
    
    #standardize macro data
    if standardize_macro:
        for m in macro_names:
            mdf[m] = standardize_macro_series(mdf[m])
    
    macros = mdf[macro_names].to_numpy().T
    data["macro"] = macros
    return data

#standardize macro economic data
def standardize_macro_series(m):
    m = np.asarray(m, float)
    return (m - m.mean()) / (m.std() + 1e-8)
