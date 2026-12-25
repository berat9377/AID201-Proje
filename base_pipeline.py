import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer

# Note: Raw date/time columns (DISCOVERY_DATE, CONT_DATE, DISCOVERY_TIME, CONT_TIME) are dropped via
# remainder='drop' in this base pipeline; temporal features will be engineered from them in Step 4.
num_cols = ['FIRE_YEAR', 'DISCOVERY_DOY', 'CONT_DOY', 'LATITUDE', 'LONGITUDE']
skewed_num_cols = ['FIRE_SIZE']
ord_cols = ['FIRE_SIZE_CLASS']
few_class_cat_cols = ['STATE', 'OWNER_DESCR', 'NWCG_REPORTING_AGENCY', 'SOURCE_SYSTEM_TYPE']
many_class_cat_cols = ['FIPS_CODE', 'NWCG_REPORTING_UNIT_ID']

# Not skewed but using median anyway; add_indicator=True flags imputed CONT_DOY rows
num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('scaler', StandardScaler())
])

# Using median to impute because values are skewed, using log transform to decrease the skew
skewed_num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
    ('scaler', StandardScaler())
])

# Imputing with most_frequent (mode). If it is not recorded it is most probably a frequent event so it is safe \
# even though it will falsely generalize.
# Encoding the FIRE_SIZE_CLASS field proper to its ordinality
ord_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(categories=[['A', 'B', 'C', 'D', 'E', 'F', 'G']]))
])

# Filling nulls with "UNKNOWN" because it could falsely claim that the most frequent state has
# a lot more than what it already has. Also reporting agencies
few_class_cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value="UNKNOWN")),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Same imputing with few class but ignoring the categories with less than 50 frequency when encoding to prevent\
# an extreme column count
many_class_cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value="UNKNOWN")),
    ('ohe', OneHotEncoder(min_frequency=50, handle_unknown='infrequent_if_exist', sparse_output=False))
])

base_preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipe, num_cols),
        ('skewed_num', skewed_num_pipe, skewed_num_cols),
        ('ord', ord_pipe, ord_cols),
        ('few_class_cat', few_class_cat_pipe, few_class_cat_cols),
        ('many_class_cat', many_class_cat_pipe, many_class_cat_cols)
    ],
    remainder='drop'
)