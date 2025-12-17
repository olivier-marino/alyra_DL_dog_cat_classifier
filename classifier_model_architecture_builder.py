from keras.models import Sequential
from keras.layers import Convolution2D, MaxPooling2D, Dense, Layer, Flatten
from tensorflow import Tensor

class ClassifierModelArchitectureBuilder:
    def __init__(self):
        self.input_layer: Tensor | None = None
        self.custom_layers: list[Layer] = []
        self.dense_layers: list[Dense] = []
        self.convolution_layers: list[tuple[Convolution2D, MaxPooling2D]] = []
        self.output_layer: Dense | None = None

    # clear des layers pour pouvoir rebuild un modèle
    def clear_input_layers(self) -> None:
        self.input_layer = None
        self.custom_layers = []

    def clear_convolution_layers(self) -> None:
        self.convolution_layers = []

    def clear_dense_layers(self) -> None:
        self.dense_layers = []

    def clear_output_layer(self) -> None:
        self.output_layer = None

    # input_layer doit etre le retour de keras.layers.Input
    def add_input_layers(self, input_layer, *custom_layers: Layer) -> None:
        self.input_layer = input_layer
        for custom_layer in custom_layers:
            self.custom_layers.append(custom_layer)

    def add_output_layer(self, class_count: int) -> None:
        self.output_layer = Dense(class_count, activation='softmax', name='output')

    def add_dense_layers(
        self,
        layers_count: int = 3,
        first_dense_layer_units: int = 512,
        units_ratio_between_layers: int = 2
    ) -> None:
        # Vérification des paramètres
        if layers_count < 1:
            raise ValueError("layers_count doit etre supèrieur à 0")
        if first_dense_layer_units < 1:
            raise ValueError("first_dense_layer_units doit etre supèrieur à 0")
        if units_ratio_between_layers < 1:
            raise ValueError("units_ratio_between_layers doit etre supèrieur à 0")
        if first_dense_layer_units // (units_ratio_between_layers ** layers_count) == 0:
            raise ValueError("Les paramètres renseignés ne permettent pas d'obtenir une série de layer dense valide. " + " -> ".join([f"{first_dense_layer_units // (units_ratio_between_layers ** layer_index)}" for layer_index in range(layers_count)]))

        # Création des couches denses
        for layer_index in range(layers_count):
            self.dense_layers.append(
                Dense(
                    first_dense_layer_units // (units_ratio_between_layers ** layer_index),
                    activation="relu",
                    name=f"dense_{layer_index}"
                )
            )

    def add_convolution_layers(
        self,
        layers_count: int = 2,
        first_convolution_layer_filters: int = 32,
        filters_factor_between_layers: int = 2,
        kernel_size: tuple[int, int] = (3, 3)
    ) -> None:
        # Vérification des paramètres
        if layers_count < 1:
            raise ValueError("layers_count doit etre supèrieur à 0")
        if first_convolution_layer_filters < 1:
            raise ValueError("first_convolution_layer_filters doit etre supèrieur à 0")
        if filters_factor_between_layers < 1:
            raise ValueError("filters_factor_between_layers doit etre supèrieur à 0")
        if kernel_size[0] < 1 or kernel_size[1] < 1:
            raise ValueError("kernel_size doit etre une paire d'entiers supèrieurs à 0")

        # TODO: ajouter une méthode pour valider
        #  que la taille de la dernière couche de sortie de convolution
        #  soit supèrieure a 0 en fonction de la taille de l'output de la couche d'input
        #  ou de la dernière couche d'input custom si il y en à
        # En l'état rien ne garantit que suite au max pooling la dimension de sortie soit > 0

        # Création des couches de convolutions
        for layer_index in range(layers_count):
            self.convolution_layers.append(
                (
                    Convolution2D(first_convolution_layer_filters, kernel_size, activation="relu", padding="same", name=f"conv2D_{layer_index}"),
                    MaxPooling2D((2, 2), name=f"pool_{layer_index}")
                )
            )

    def build_model(self) -> Sequential:
        if self.input_layer is None:
            raise ValueError("Nécessite d'apeller d'abord add_input_layer(Input(...))")
        if self.output_layer is None:
            raise ValueError("Nécessite d'apeller d'abord add_output_layer(class_count: int)")
        
        model: Sequential = Sequential()
        # Couches d'input / preprocess
        model.add(self.input_layer)
        for custom_layer in self.custom_layers:
            model.add(custom_layer)

        # Couches de convolutions
        for convolution_layer in self.convolution_layers:
            model.add(convolution_layer[0]) # Convolution2D
            model.add(convolution_layer[1]) # MaxPooling2D

        model.add(Flatten())

        # Couches denes
        for dense_layer in self.dense_layers:
            model.add(dense_layer)

        model.add(self.output_layer)

        return model


# DEBUG
if __name__ == "__main__":
    print("\nClassifierModelArchitectureBuilder tests\n")
    c = ClassifierModelArchitectureBuilder()
    c.add_dense_layers(512, 6, 1)