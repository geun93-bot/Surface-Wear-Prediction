"""Architectures of the three forecasting networks (TensorFlow 2.15.1 / Keras 2).

Each network maps three past height maps, each divided by the initial maximum height s0 of the same
surface, to three future height maps 500 cycles apart. Tensors have shape (batch, frames, 128, 128, 1).

- convlstm_seq2seq: ConvLSTM encoder-decoder (8 filters, 3x3 kernels, ReLU, layer normalization;
  19,305 trainable parameters). The decoder input is the last n_out frames of the encoder input, and the
  decoder starts from the final encoder state.
- stacked_cnn: stacked-frame convolutional network; the three input frames enter as channels
  (five 3x3 convolutional layers of 24 channels with ReLU and layer normalization, then a linear 3x3
  output convolution; 22,395 trainable parameters).
- pixel_lstm: pixel-wise LSTM; every grid point is an independent sequence without spatial coupling
  (64 units; 17,091 trainable parameters).
"""
import tensorflow as tf
from tensorflow.keras import Model, layers

H = W = 128


def convlstm_seq2seq(n_in=3, n_out=3, f=8, k=(3, 3)):
    enc_in = layers.Input((n_in, H, W, 1), name='encoder_input')
    x = layers.ConvLSTM2D(f, k, padding='same', return_sequences=True, activation='relu',
                          name='encoder_convlstm_1')(enc_in)
    x = layers.LayerNormalization(name='encoder_ln_1')(x)
    x = layers.ConvLSTM2D(f, k, padding='same', return_sequences=True, activation='relu',
                          name='encoder_convlstm_2')(x)
    x = layers.LayerNormalization(name='encoder_ln_2')(x)
    _, h, c = layers.ConvLSTM2D(f, k, padding='same', return_sequences=False, return_state=True,
                                activation='relu', name='encoder_convlstm_3')(x)
    dec_in = layers.Input((n_out, H, W, 1), name='decoder_input')
    d = layers.ConvLSTM2D(f, k, padding='same', return_sequences=True, activation='relu',
                          name='decoder_convlstm_1')(dec_in, initial_state=[h, c])
    d = layers.LayerNormalization(name='decoder_ln_1')(d)
    d = layers.ConvLSTM2D(f, k, padding='same', return_sequences=True, activation='relu',
                          name='decoder_convlstm_2')(d)
    d = layers.LayerNormalization(name='decoder_ln_2')(d)
    out = layers.TimeDistributed(layers.Conv2D(1, k, padding='same', activation='relu'),
                                 name='decoder_final_conv2d')(d)
    return Model([enc_in, dec_in], out, name=f'convlstm_{n_in}in')


def stacked_cnn(n_in=3, n_out=3, ch=24, depth=5):
    inp = layers.Input((n_in, H, W, 1), name='encoder_input')
    x = layers.Lambda(lambda t: tf.transpose(t[..., 0], [0, 2, 3, 1]), name='frames_to_channels')(inp)
    for i in range(depth):
        x = layers.Conv2D(ch, 3, padding='same', activation='relu', name=f'conv_{i + 1}')(x)
        x = layers.LayerNormalization(axis=-1, name=f'ln_{i + 1}')(x)
    x = layers.Conv2D(n_out, 3, padding='same', name='conv_out')(x)
    out = layers.Lambda(lambda t: tf.transpose(t, [0, 3, 1, 2])[..., None], name='channels_to_frames')(x)
    return Model(inp, out, name='stacked_cnn')


def pixel_lstm(n_in=3, n_out=3, units=64):
    inp = layers.Input((n_in, H, W, 1), name='encoder_input')
    x = layers.Lambda(lambda t: tf.reshape(tf.transpose(t, [0, 2, 3, 1, 4]), [-1, n_in, 1]),
                      name='pixels_to_batch')(inp)
    x = layers.LSTM(units, unroll=True, name='pixel_lstm')(x)
    x = layers.Dense(n_out, name='dense_out')(x)
    out = layers.Lambda(lambda t: tf.transpose(tf.reshape(t, [-1, H, W, n_out]), [0, 3, 1, 2])[..., None],
                        name='batch_to_frames')(x)
    return Model(inp, out, name='pixel_lstm')


def build(arch, n_in=3, n_out=3):
    """arch: 'convlstm', 'cnn', or 'lstm'."""
    if arch == 'convlstm':
        return convlstm_seq2seq(n_in, n_out)
    if arch == 'cnn':
        return stacked_cnn(n_in, n_out)
    if arch == 'lstm':
        return pixel_lstm(n_in, n_out)
    raise ValueError(arch)


if __name__ == '__main__':
    for name in ('convlstm', 'cnn', 'lstm'):
        model = build(name)
        print(name, model.count_params())
