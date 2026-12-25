import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
from feature_eng import ENGINEERED_NUM, ENGINEERED_FLAG, ENGINEERED_CAT

# Not including nearby fires same day to num_cols because it does not need imputation or scaling
num_cols = ['FIRE_YEAR', 'DISCOVERY_DOY', 'CONT_DOY', 'LATITUDE', 'LONGITUDE'] + ['DOY_SIN', 'DOY_COS']

skewed_num_cols = ['FIRE_SIZE', 'NEARBY_FIRES_SAME_DAY']
ord_cols = ['FIRE_SIZE_CLASS']
flag_cols = ENGINEERED_FLAG  # ['IS_WEEKEND', 'IS_JULY4_WINDOW', 'IS_NIGHT']
few_class_cat_cols = ['STATE', 'OWNER_DESCR', 'NWCG_REPORTING_AGENCY', 'SOURCE_SYSTEM_TYPE'] + ENGINEERED_CAT
many_class_cat_cols = ['FIPS_CODE', 'NWCG_REPORTING_UNIT_ID']

num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('scaler', StandardScaler())
])

skewed_num_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
    ('scaler', StandardScaler())
])

ord_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(categories=[['A', 'B', 'C', 'D', 'E', 'F', 'G']]))
])

flag_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value=0, add_indicator=True))
])

few_class_cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value="UNKNOWN")),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

many_class_cat_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value="UNKNOWN")),
    ('ohe', OneHotEncoder(min_frequency=50, handle_unknown='infrequent_if_exist', sparse_output=False))
])

fe_preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipe, num_cols),
        ('skewed_num', skewed_num_pipe, skewed_num_cols),
        ('ord', ord_pipe, ord_cols),
        ('flag', flag_pipe, flag_cols),
        ('few_class_cat', few_class_cat_pipe, few_class_cat_cols),
        ('many_class_cat', many_class_cat_pipe, many_class_cat_cols),
    ],
    remainder='drop'
)