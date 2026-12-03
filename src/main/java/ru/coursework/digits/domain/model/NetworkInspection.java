package ru.coursework.digits.domain.model;

import java.util.Arrays;

public record NetworkInspection(
        double[] input,
        double[] hiddenActivations,
        double[] outputProbabilities,
        double[] firstLayerWeights,
        int hiddenSize
) {
    public NetworkInspection {
        input = Arrays.copyOf(input, input.length);
        hiddenActivations = Arrays.copyOf(hiddenActivations, hiddenActivations.length);
        outputProbabilities = Arrays.copyOf(outputProbabilities, outputProbabilities.length);
        firstLayerWeights = Arrays.copyOf(firstLayerWeights, firstLayerWeights.length);
    }

    @Override
    public double[] input() {
        return Arrays.copyOf(input, input.length);
    }

    @Override
    public double[] hiddenActivations() {
        return Arrays.copyOf(hiddenActivations, hiddenActivations.length);
    }

    @Override
    public double[] outputProbabilities() {
        return Arrays.copyOf(outputProbabilities, outputProbabilities.length);
    }

    @Override
    public double[] firstLayerWeights() {
        return Arrays.copyOf(firstLayerWeights, firstLayerWeights.length);
    }
}
