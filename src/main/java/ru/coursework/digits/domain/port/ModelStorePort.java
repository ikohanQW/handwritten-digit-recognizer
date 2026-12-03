package ru.coursework.digits.domain.port;

import ru.coursework.digits.domain.model.NeuralNetworkState;

import java.io.IOException;
import java.nio.file.Path;

public interface ModelStorePort {
    void save(Path path, NeuralNetworkState state) throws IOException;

    NeuralNetworkState load(Path path) throws IOException;
}
