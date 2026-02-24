import os

# Provides sample images for testing 
from skimage import data

# Modify image size
# rescale() => Scale image proportionally
# resize() => Resize to exact dimesions
from skimage.transform import rescale, resize

# Display images and plots
import matplotlib.pyplot as plt

# NUMPY => Core Numerical library
import numpy as np
from numpy import expand_dims # Add extra dimension
from numpy import zeros # Create array filled with 0
from numpy import ones # Create array filled with 1
from numpy.random import randn # Random numbers (normal distribution)
from numpy.random import randint # Random Integers

# Create structured tabular data
from pandas import DataFrame

# TensorFlow Keras

# Optimizer algorithm for training neural network
# Adam => Combines momentum + adaptive learning rate 
from tensorflow.keras.optimizers import Adam

# Create a stack-based neural network (Layers are added one after another)
from tensorflow.keras.models import Sequential

# Building blocks of Generator and Discriminator

from tensorflow.keras.layers import Dense # Fully connected layer.
from tensorflow.keras.layers import Reshape # Changes shape of tensor. (Vector -> Image-like structure)
from tensorflow.keras.layers import Flatten # Converts 2D/3D input into 1D vector
from tensorflow.keras.layers import Conv2D # 2D Convolution layer. (Used in Discriminator)
from tensorflow.keras.layers import Conv2DTranspose # Deconvolution (Used in Generator)
from tensorflow.keras.layers import LeakyReLU # Activation Function (Better than ReLU for GAN)
from tensorflow.keras.layers import Dropout # Regularization technique.


# Create a discriminator mode.
#   32 x 32 -> Image width & height
#   3 -> RGB Channels
#   So input = 32 x 32 color image
def define_discriminator(in_shape=(32, 32, 3)):

  # Using a Stacked layer architecture
  model = Sequential()



  # First Convolution (Downsampling)

  model.add(Conv2D(128, (3, 3), strides=(2, 2), padding='same', input_shape=in_shape))
  """
    Conv2D => Its a layer that helps a computer look at an image and find patterns.

     128 filters -> Identify 128 different types of patterns/filters.
                      Each filter is 3 x 3
                      So each filter has 9 value inside
                        Each filter:
                          1. Looks at 3x3 pixels
                          2. Multiplies numbers
                          3. Adds them
                          4. Produces one number
                          5. Moves forward
    
     3 x 3 Kernal -> look small parts and tries to detect: 
                      - Edges
                      - Shapes
                      - Lines
                      - Patterns 
    
     stride(2, 2) -> Instead of moving 1 pixel, move 2
                      So image becomes smaller (Reduce the size)
                      32 x 32 -> 16 x 16 (We don't need every tiny detail (Only need important features.))
    
     padding='same' -> We add zeros around the border (Adding extra border around image so convolution works better.)
    
     input_shape=in_shape -> (32 x 32 x 3)
                                32 x 32 -> Image width & height
                                3 -> RGB Channels


    OUTPUT: 16 x 16 x 128
  """

  model.add(LeakyReLU(alpha=0.2))
  """
    Why do we need Activation Function?
      Neural networks are made of math
      Without Activation Function,
        The network becomes just a simple calculator.
        
        It cannot learn complex patterns

    LeakyReLU => LeakyRectified Linear Unit
                  A type of activation function that keeps positive values same
                  and Keeps negative values small (not zero).

    What is ReLU?
      If number is positive -> keep it
      If number is negative -> make it 0

      Eg:
        Input: 5 -> Output: 5
        Input: -5 -> Output: 0

      Problem:
        If neuron keeps giving negative value
        It becomes 0 fovever.
        Then it stops learning.
        This is called:
          "Dying ReLU" problem

    What is LeakyReLU?
      If number is positive -> keep it
      If number is negative -> make it 0.2
    
    alpha=0.2 -> If Input = 10 -> Output = 10
                 If Input = -10 -> Output = 0.2

                 Why 0.2?
                  In GAN discriminators, 0.2 works well.
  """

  # Second Convolution (Downsampling)

  model.add(Conv2D(128, (3, 3), strides=(2, 2), padding='same')) # OUTPUT: 8 x 8 x 128

  model.add(LeakyReLU(alpha=0.2))
  """
    Eg:
      Input: 5 -> Output: 5
      Input: -3 -> Output: -0.6   (because -3 x 0.2)
  """


  model.add(Flatten())
  """
    Before this layer, the data looks like this:
      8 x 8 x 128 -> Its 3D

      But the final decision layer (Dense layer) need 
      a single list of numbers, not 3D
        
    So Flatten does => 8 x 8 x 128 -> 8192
    Now it becomes => [0.2, 1.5, -0.3, 0.9, ... 8192 values]

    It converts 3D -> 1D
  """

  model.add(Dropout(0.4))
  """
    Dropout => Regularization technique.
              It Randomly ignore 40% of neurons during training

              Why?
                If the discriminator becomes too powerful,
                the generator can never win.

                So we weakend it slightly.

                It also prevents overfitting.
  """


  # Dense Layer

  model.add(Dense(1, activation='sigmoid'))
  """
    Dense(1) => Only ONE output number.

    Sigmoid activation means:
      Output will be between 0 and 1
    Eg:
        0.95 → Real
        0.12 → Fake
        0.60 → Maybe real
  """


  # Compile Model

  opt = Adam(learning_rate=0.0002, beta_1=0.5)
  """
    OPTIMIZER

    What is an optimizer?
      After the model makes a mistake,
      the optimizer adjusts the weights to reduce that mistake.
    
    Why Adam?
      Adam is a smart optimizer

      it: 
        - Adjusts learning speed automatically
        - Works very well for GANs
        - Is stable
    
    learning_rate=0.0002
      learning_rate -> How big the correction step is
                        If too big:
                          - Model becomes unstable

                        If too small:
                          - Learning becomes very slow
                        
                        In GANs, 0.0002 is commonly used because it's stable.
    
    beta_1=0.5
      beta_1 -> Adam uses something called 'Momentum'
                Normally beta_1 = 0.9

                But in GANs, 0.5 is commonly used.
  """

  model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
  """
    This tells the model:
    1. How to measure mistakes -> loss
    2. How to fix mistakes -> optimizer
    3. What to display -> accuracy


    What is binary_crossentropy?
      Beacuse the output is:
        - 1 -> Real
        - 0 -> Fake
      That's a binary problem (2 Classes)/

      Binary crossentropy measures:
        "How far the prediction is from the correct answer"

      Eg:
        If true label = 1 (real)

        Prediction = 0.95 -> small error
        Prediction = 0.12 -> large error
        Prediction = 0.60 -> medium error
      
        Binary Crossentropy calculates that error.




    What is metrics=['accuracy']?
      Accuracy -> "How many predictions were correct?"

      Eg:
        If model checks 100 images:
          80 correct → accuracy = 80%

          This is just for monitoring.

    """

  return model