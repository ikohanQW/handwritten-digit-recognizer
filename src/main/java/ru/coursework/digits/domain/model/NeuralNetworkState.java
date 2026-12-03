package ru.coursework.digits.domain.model;

import java.util.Arrays;
import java.util.List;

public record NeuralNetworkState(
        int inputSize,
        int hiddenSize,
        int outputSize,
        double[] inputWeights,
        double[] hiddenBiases,
        double[] outputWeights,
        double[] outputBiases,
        List<DigitSample> personalExamples
) {
    private static final int MAX_PARAMETER_COUNT = 10_000_000;

    public NeuralNetworkState {
        validateArchitecture(inputSize, hiddenSize, outputSize);

        inputWeights = copyParameters(inputWeights, inputSize * hiddenSize);
        hiddenBiases = copyParameters(hiddenBiases, hiddenSize);
        outputWeights = copyParameters(outputWeights, hiddenSize * outputSize);
        outputBiases = copyParameters(outputBiases, outputSize);
        personalExamples = List.copyOf(personalExamples);

        if (personalExamples.size() > 200 || (!personalExamples.isEmpty() && inputSize != DigitSample.PIXEL_COUNT)) {
            throw new IllegalArgumentException("Некорректное число личных примеров");
        }
    }

    public NeuralNetworkState(int inputSize, int hiddenSize, int outputSize, double[] inputWeights,
                              double[] hiddenBiases, double[] outputWeights, double[] outputBiases) {
        this(inputSize, hiddenSize, outputSize, inputWeights, hiddenBiases, outputWeights, outputBiases, List.of());
    }

    public static void validateArchitecture(int inputSize, int hiddenSize, int outputSize) {
        if (inputSize < 1 || hiddenSize < 1 || outputSize < 1) {
            throw new IllegalArgumentException("Размеры слоёв модели должны быть положительными");
        }

        long parameterCount = (long) inputSize * hiddenSize + hiddenSize
                + (long) hiddenSize * outputSize + outputSize;

        if (parameterCount > MAX_PARAMETER_COUNT) {
            throw new IllegalArgumentException("Модель содержит слишком много параметров");
        }
    }

    private static double[] copyParameters(double[] values, int expectedLength) {
        if (values == null || values.length != expectedLength) {
            throw new IllegalArgumentException("Число параметров не соответствует размерам слоёв");
        }

        double[] copy = Arrays.copyOf(values, values.length);

        for (double value : copy) {
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("Параметры модели должны быть конечными числами");
            }
        }

        return copy;
    }

    @Override
    public double[] inputWeights() {
        return Arrays.copyOf(inputWeights, inputWeights.length);
    }

    @Override
    public double[] hiddenBiases() {
        return Arrays.copyOf(hiddenBiases, hiddenBiases.length);
    }

    @Override
    public double[] outputWeights() {
        return Arrays.copyOf(outputWeights, outputWeights.length);
    }

    @Override
    public double[] outputBiases() {
        return Arrays.copyOf(outputBiases, outputBiases.length);
    }
}
