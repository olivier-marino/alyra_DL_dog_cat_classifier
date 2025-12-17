import tensorflow as tf
import numpy as np
from keras.layers import Layer
from PIL import Image, ImageOps

class LoadImageLayer(Layer):
    def __init__(
        self,
        images_dir: str,
        size: tuple[int, int],
        **kwargs
    ):
        super().__init__(trainable=False, **kwargs)
        self.size: tuple[int, int] = size
        self.images_dir: str = images_dir

    def compute_output_shape(self, input_shape):
        return (input_shape[0] if len(input_shape) > 0 else None, self.size[0], self.size[1], 3)

    def call(self, paths: tf.Tensor) -> np.ndarray:
        # print('\ncall 0:', type(paths), '\n', paths)
        # print('\ncall 1:', [path for path in paths])
        # print('\ncall 2:', [path.numpy()[0] for path in paths])
        # print('\ncall 3:', [path.numpy()[0].decode('UTF-8') for path in paths])
        return np.asarray([self._load_image(path.numpy()[0].decode('UTF-8')) for path in paths])
    
    def _load_image(self, path: str) -> np.ndarray:
        i = Image.open(f"{self.images_dir}/{path}")
        i = ImageOps.pad(i, self.size)
        i = i.convert("RGB")
        return np.asarray(i)