package ru.coursework.digits.domain.port;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.model.NetworkInspection;
import ru.coursework.digits.domain.model.NeuralNetworkState;
import ru.coursework.digits.domain.model.Prediction;

import java.util.List;

public interface NeuralNetworkPort {
    Prediction predict(double[] pixels);

    NetworkInspection inspect(double[] pixels);

    double trainBatch(List<DigitSample> batch, double learningRate);

    default void learnExample(DigitSample sample) {
        throw new UnsupportedOperationException("Модель не поддерживает личные примеры");
    }

    NeuralNetworkState snapshot();

    void restore(NeuralNetworkState state);
}
