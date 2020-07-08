Options in libodm include:

- s: set the solver of ODM
  - 0: dual coordinate descent
  - 1: trust region Newton method
  - 2: stochastic variance-reduced gradient (svrg)
- k: set the kernel function
  - 0: linear
  - 1: polynomial
  - 2: radial basis function (rbf)
  - 3: sigmoid
- l: set the parameter lambda of ODM
- m: set the parameter mu of ODM
- t: set the parameter theta of ODM
- d: set the parameter degree of polynomial kernel
- g: set the parameter gamma of polynomial / rbf / sigmoid kernel
- c: set the parameter coef0 of polynomial / sigmoid kernel
- f: set the scan frequency in each outer loop of svrg
- e: set the eps of the termination criterion
- q: quiet mode, output no intermediate information during optimization process
- b: bias, append an all one feature to feature matrix

libodm can be called from cmd, python and octave / matlab:

## cmd
For Linux / Mac users, open the terminal to the "libodm" directory, and type `make` to build the binary "libodm-train" and "libodm-predict". For Windows users, the executable "libodm-train.exe" and "libodm-predict.exe" have already been available in the "windows" directory. To rebuild them via MinGW, open the cmd to the "libodm" directory, and type `mingw32-make -f Makefile.win`. The usages can be found in demos.sh and demos.bat.

```shell
mkdir -p model result

# train [options] training_data [output_model]
./libodm-train -s 0 -k 0 -l 64 -m 0.4 -t 0.9 -e 0.001 -b data/svmguide1_train model/svmguide1_train.model

# test [options] test_data model prediction
./libodm-predict data/svmguide1_test model/svmguide1_train.model result/pre_labels
```

## python

For Linux / Mac users, open the terminal to the "libodm" directory, and type `make` to build the shared library "libodm.so". For Windows users, the binary "libodm.dll" has already been available in the "windows" directory. To rebuild it via MinGW, open the visual studio terminal to the "libodm" directory, and type `mingw32-make`.

You can find a demo file in the "python" directory.

### import modules

```python
import numpy as np
import scipy.io as scio
from odm import libodm, parameter, problem, read_libsvm_format, toPyFormat
```

The module odm is the odm.py file in the "python" directory.

### load data sets

For data sets in libsvm format, use the `odm.read_libsvm_format()`:

```python
y, X = read_libsvm_format(data_file_name, return_scipy=True)
```

If `return_scipy=True`, the returned y is `numpy.ndarray` and X is `scipy.sparse.csr_matrix`; otherwise, as default, y is `list`, X is `list` of `dict`.

For data sets of .mat format, use the `scipy.io.loadmat()`:

```python
data = scio.loadmat(data_file_name)
y, X = np.squeeze(data['y']), data['X']
```

### problem class

This class is implemented in odm.py to preprocess the data, and the initialization function is `problem(y, X, bias=0)`:

- y can be `list`, `tuple` or `ndarray`.
- X can be `list` or `tuple` whose entry can be `list`, `tuple`, `dict`, `ndarray`, `(list, list)`, `(tuple, tuple)`. The last two cases are `tuple` of only two `list` or `tuple`, which are index and value of non-zero features respectively; X can also be a two dimensional `ndarray` or a sparse matrix in `scipy.sparse`.
- If `bias=1`, each example will be appended with a feature of 1. `bias` is 0 as default.

### parameter class
This class is implemented in odm.py to read parameters, and the initialization function takes the form as `parameter('-s 0 -k 0 -l 64 -m 0.4 -t 0.9 -e 0.001')`. The legality of parameters can be checked by `libodm.check_parameter()`:

```python
err_msg = libodm.check_parameter(param)
if err_msg :
    raise ValueError('Error: %s' % err_msg)
```

### train and predict

To train the model and predict for unseen data, use `libodm.train()` and `libodm.predict()` functions:

```python
model = libodm.train(prob_train, param)
prediction = libodm.predict(prob_test, model)
```

- `libodm.train` returns a pointer to the struct `model`, which can be converted to the `odm.model` class via `odm.toPyFormat()`.
- `libodm.predict` returns a pointer to the struct `prediction`, which can be converted to the `odm.prediction` class in a similar way, and the predicted results are stored in `pre.pre_acc`, `pre.get_pre_label()`, `pre.get_pre_value()`.

## octave / matlab

Open octave / matlab to the "octave" directory and run "make.m" to build the "train.mex*" and "predict.mex*" files. For Windows users, these files have already been available in the "windows" directory.

You can find a demo file in the "octave" directory.

```ocatve
addpath('../windows');
load('../data/svmguide1_sparse.mat');
model = train(y_train, X_train, '-s 0 -k 0 -l 64 -m 0.4 -t 0.9 -e 0.01 -b'); 
[pre_acc, pre_label, pre_value] = predict(y_test, X_test, model);
```

Different from the python interface, here y must be a column vector, X must be a column sparse matrix (one sample per column), and `bias=1` is set via parameter `-b`.