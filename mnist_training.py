import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf



(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train, x_test = x_train / 255.0, x_test / 255.0


x_train = x_train.reshape(-1,28,28,1)
x_test = x_test.reshape(-1,28,28,1)


l2reg1 = tf.keras.regularizers.L2(1e-4)
l2reg2 = tf.keras.regularizers.L2(1e-5)

model = tf.keras.models.Sequential([
  tf.keras.Input((28,28,1)),

  tf.keras.layers.Conv2D(filters=16, kernel_size=(6,6),padding='same', activation='gelu'),
  tf.keras.layers.MaxPooling2D((2,2)),
  tf.keras.layers.Dropout(0.15),

  tf.keras.layers.Conv2D(filters=16, kernel_size=(3,3), padding='same', activation='gelu', kernel_regularizer=l2reg2),
  tf.keras.layers.MaxPooling2D((2,2)),
  tf.keras.layers.Dropout(0.2),
  
  tf.keras.layers.Flatten(),

  tf.keras.layers.Dense(256, activation='gelu', kernel_regularizer=l2reg1),
  tf.keras.layers.Dropout(0.2),

  tf.keras.layers.Dense(256, activation='gelu', kernel_regularizer=l2reg2),
  tf.keras.layers.Dropout(0.15),
  
  tf.keras.layers.Dense(10,activation='softmax')
])


print(model.summary())

lossf = tf.keras.losses.SparseCategoricalCrossentropy()

expo = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=1e-3,
    decay_steps=3000,
    decay_rate=0.8,
)
adamw = tf.keras.optimizers.AdamW( use_ema=True, ema_momentum=0.96, learning_rate=expo)


model.compile(optimizer= adamw,
              loss=lossf,
              metrics=['accuracy'])

print("compiled.")

earlystop = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True, mode='max' )

hist = model.fit(x_train, y_train, validation_data=(x_test,y_test) , epochs=20, batch_size=16, shuffle=True, callbacks=[earlystop])

model.evaluate(x_test,  y_test, verbose=2)


acc = hist.history.get('accuracy')
test_acc = hist.history.get('val_accuracy')

loss = hist.history.get('loss')
test_loss = hist.history.get('val_loss')


fig, (ax1,ax2) = plt.subplots(1,2,figsize=(14,5))
ax1.set_title('Accuracy over all epochs')
ax1.set_xticks(range(len(acc)))
ax1.set_xlabel('epochs')
ax1.set_ylabel('accuracy')
ax1.plot(acc, label="training", color="red")
ax1.plot(test_acc, label="validation", color="blue")
ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=1.)


ax2.set_title('Loss over all epochs')
ax2.set_xticks(range(len(loss)))
ax2.set_xlabel('epochs')
ax2.set_ylabel('loss')
ax2.plot(loss, label="training", color="red")
ax2.plot(test_loss, label="validation", color="blue")
ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=1.)


plt.tight_layout()
plt.show()

