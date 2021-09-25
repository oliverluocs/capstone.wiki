## Overview
This project was created in order to predict housing prices in the area of Boston MA using The Boston Housing Dataset. To accomplish this goal we will create a neural network and make a model that will accurately predict housing prices. In total, we will create 5 models and select the one that is most accurate. 

## The Boston Housing Dataset

The Boston Housing Dataset is a derived from information collected by the U.S. Census Service concerning housing in the area of Boston MA. The following describes the dataset columns:

* CRIM - per capita crime rate by town
* ZN - proportion of residential land zoned for lots over 25,000 sq.ft.
* INDUS - proportion of non-retail business acres per town.
* CHAS - Charles River dummy variable (1 if tract bounds river; 0 otherwise)
* NOX - nitric oxides concentration (parts per 10 million)
* RM - average number of rooms per dwelling
* AGE - proportion of owner-occupied units built prior to 1940
* DIS - weighted distances to five Boston employment centres
* RAD - index of accessibility to radial highways
* TAX - full-value property-tax rate per $10,000
* PTRATIO - pupil-teacher ratio by town
* B - 1000(Bk - 0.63)^2 where Bk is the proportion of blacks by town
* LSTAT - % lower status of the population
* MEDV - Median value of owner-occupied homes in $1000's

## Using ANN Model

First, you must have these libraries installed by using the install.packages function.

    library(keras)
    library(mlbench)
    library(dplyr)
    library(magrittr)
    library(neuralnet)

Then we can load and prepare the data from the mlbench library.

    data("BostonHousing")
    data <- BostonHousing
    str(data)
    data %<>% mutate_if(is.factor, as.numeric)

Now we can Visualize the neural network by creating an ANN chart.

    n <- neuralnet(medv ~ crim+zn+indus+chas+nox+rm+age+dis+rad+tax+ptratio+b+lstat,
               data = data, 
               hidden = c(10,5),  
               linear.output = F,  
               lifesign = 'full',
               rep=1)

After defining the model we can plot it.

    plot(n,
     col.hidden = 'darkgreen',
     col.hidden.synapse = 'darkgreen',
     show.weights = F,
     information = F,
     fill = 'lightblue')

Then we can convert the dataset to a matrix table

    data <- as.matrix(data)
    dimnames(data) <- NULL

After that, we will split the dataset into the training set and the testing set. The training set consists of 70% of the data and is used to train our model, while the testing set consists of 30% of the data and is used to test our model.

    set.seed(1234) # let dataset random select the training data and testing data
    ind <- sample(2, nrow(data), replace = T, prob = c(.7, .3))  
    training <- data[ind==1,1:13]  
    test <- data[ind==2, 1:13]   
    trainingtarget <- data[ind==1, 14] 
    testtarget <- data[ind==2, 14]

Now we will normalize the training set and the testing set.

    m <- colMeans(training) 
    s <- apply(training, 2, sd) 
    training <- scale(training, center = m, scale = s)  
    test <- scale(test, center = m, scale = s)

Now we will create the model.

    model <- keras_model_sequential()
    model %>% #1 -- use 1 hidden layer with 5 neurons, input with 13 neurons(13 variables- columns)
      layer_dense(units = 5, activation = 'relu', input_shape = c(13)) %>%  # Applies the rectified linear unit (relu) activation function.
      layer_dense(units = 1) # ouput 1 neuron

    model %>% #2 -- use 2 hidden layer with 10 and 5 neurons, input with 13 neurons(13 variables- columns)
      layer_dense(units = 10, activation = 'relu', input_shape = c(13)) %>%  # Applies the rectified linear unit (relu) activation function.
      layer_dense(units=5, activation = 'relu') %>%
      layer_dense(units = 1) # ouput 1 neuron

    model %>% # 3 -- use 3 layers
      layer_dense(units = 100, activation = 'relu', input_shape = c(13)) %>%
      layer_dense(units = 50, activation = 'relu') %>%
     layer_dense(units = 20, activation = 'relu') %>%
      layer_dense(units = 1)

    model %>% # 4 -- use 3 layers with dropout
      layer_dense(units = 100, activation = 'relu', input_shape = c(13)) %>%
      layer_dropout(rate=0.4) %>%  # 40% of 100 neurons will be dropped which means won't be used in trainging
      layer_dense(units = 50, activation = 'relu') %>%
      layer_dropout(rate=0.3) %>%
      layer_dense(units = 20, activation = 'relu') %>%
     layer_dropout(rate=0.2) %>%
      layer_dense(units = 1)

    model %>% #5 -- use 4 layers with dropout
      layer_dense(units = 300, activation = 'relu', input_shape = c(13)) %>%
      layer_dropout(rate=0.4) %>%
      layer_dense(units = 150, activation = 'relu') %>%
      layer_dropout(rate=0.35) %>%
      layer_dense(units = 50, activation = 'relu') %>%
      layer_dropout(rate=0.3) %>%
      layer_dense(units = 20, activation = 'relu') %>%
      layer_dropout(rate=0.2) %>%
      layer_dense(units = 1)

Now we will compile the data.

    model %>% compile(loss = 'mse',
                  optimizer = 'rmsprop', 
                  metrics = 'mae'

## Sample Output

After that, we will fit the model to chart the difference of training model prediction with real target value.

    mymodel <- model %>%
      fit(training,
          trainingtarget,
          epochs = 100,
          batch_size = 32,
          validation_split = 0.2)

This is the end part of the Epoches

    Epoch 98/100
       9/9 [==============================] - 0s 22ms/step - loss: 37.0729 - mae: 4.4379 - val_loss: 18.6389 - val_mae: 3.2995
    Epoch 99/100
       9/9 [==============================] - 0s 24ms/step - loss: 36.5448 - mae: 4.4792 - val_loss: 20.6232 - val_mae: 3.4995
    Epoch 100/100
       9/9 [==============================] - 0s 22ms/step - loss: 32.3001 - mae: 4.1750 - val_loss: 19.3915 - val_mae: 3.5270

Finally, we will evaluate the model.

    model %>% evaluate(test, testtarget)
    pred <- model %>% predict(test)
    mean((testtarget-pred)^2)
    plot(testtarget, pred)

This is the result

    5/5 [==============================] - 0s 1ms/step - loss: 31.1967 - mae: 3.1924
         loss       mae 
    31.196722  3.192352 

Our model achieved ~31% accuracy on the test set

## Conclusion
After evaluating the five models by using Machine Learning (ANN) algorithm, we found out that the models have varying accuracy. 






