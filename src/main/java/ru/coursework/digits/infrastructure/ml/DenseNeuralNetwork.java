package ru.coursework.digits.infrastructure.ml;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.model.NetworkInspection;
import ru.coursework.digits.domain.model.NeuralNetworkState;
import ru.coursework.digits.domain.model.Prediction;
import ru.coursework.digits.domain.port.NeuralNetworkPort;

import java.util.Arrays;
import java.util.List;
import java.util.Random;

public final class DenseNeuralNetwork implements NeuralNetworkPort {
    private static final double MOMENTUM = 0.9;
    private static final int OUTPUT_SIZE = 10;

    private final int inputSize;
    private final int hiddenSize;
    private final PersonalExampleMemory personalMemory = new PersonalExampleMemory();

    private final double[] inputWeights;
    private final double[] hiddenBiases;
    private final double[] outputWeights;
    private final double[] outputBiases;

    private final double[] inputVelocity;
    private final double[] hiddenBiasVelocity;
    private final double[] outputVelocity;
    private final double[] outputBiasVelocity;

    public DenseNeuralNetwork(int inputSize, int hiddenSize, long seed) {
        NeuralNetworkState.validateArchitecture(inputSize, hiddenSize, OUTPUT_SIZE);
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        inputWeights = new double[inputSize * hiddenSize];
        hiddenBiases = new double[hiddenSize];
        outputWeights = new double[hiddenSize * OUTPUT_SIZE];
        outputBiases = new double[OUTPUT_SIZE];
        inputVelocity = new double[inputWeights.length];
        hiddenBiasVelocity = new double[hiddenBiases.length];
        outputVelocity = new double[outputWeights.length];
        outputBiasVelocity = new double[outputBiases.length];
        initialize(seed);
    }

    @Override
    public synchronized Prediction predict(double[] pixels) {
        ForwardPass pass = forward(pixels);

        return Prediction.from(personalMemory.adjust(pixels, pass.probabilities));
    }

    @Override
    public synchronized NetworkInspection inspect(double[] pixels) {
        ForwardPass pass = forward(pixels);

        return new NetworkInspection(
                pixels,
                pass.hidden,
                personalMemory.adjust(pixels, pass.probabilities),
                inputWeights,
                hiddenSize
        );
    }

    @Override
    public synchronized double trainBatch(List<DigitSample> batch, double learningRate) {
        if (batch == null || batch.isEmpty()) {
            throw new IllegalArgumentException("Пакет обучения пуст");
        }

        if (!Double.isFinite(learningRate) || learningRate <= 0.0 || learningRate > 1.0) {
            throw new IllegalArgumentException("Скорость обучения должна быть конечным числом в диапазоне (0; 1]");
        }

        double[] gradInput = new double[inputWeights.length];
        double[] gradHiddenBias = new double[hiddenBiases.length];
        double[] gradOutput = new double[outputWeights.length];
        double[] gradOutputBias = new double[outputBiases.length];
        double totalLoss = 0.0;

        for (DigitSample sample : batch) {
            double[] pixels = sample.pixels();
            ForwardPass pass = forward(pixels);
            totalLoss -= Math.log(Math.max(1e-12, pass.probabilities[sample.label()]));

            double[] outputDelta = Arrays.copyOf(pass.probabilities, OUTPUT_SIZE);
            outputDelta[sample.label()] -= 1.0;

            for (int output = 0; output < OUTPUT_SIZE; output++) {
                gradOutputBias[output] += outputDelta[output];
                int offset = output * hiddenSize;

                for (int hidden = 0; hidden < hiddenSize; hidden++) {
                    gradOutput[offset + hidden] += outputDelta[output] * pass.hidden[hidden];
                }
            }

            for (int hidden = 0; hidden < hiddenSize; hidden++) {
                double propagated = 0.0;

                for (int output = 0; output < OUTPUT_SIZE; output++) {
                    propagated += outputWeights[output * hiddenSize + hidden] * outputDelta[output];
                }

                double hiddenGradient = pass.hiddenPreActivation[hidden] > 0.0 ? propagated : 0.0;
                gradHiddenBias[hidden] += hiddenGradient;
                int offset = hidden * inputSize;

                for (int input = 0; input < inputSize; input++) {
                    gradInput[offset + input] += hiddenGradient * pixels[input];
                }
            }
        }

        double scale = 1.0 / batch.size();
        update(inputWeights, inputVelocity, gradInput, learningRate, scale);
        update(hiddenBiases, hiddenBiasVelocity, gradHiddenBias, learningRate, scale);
        update(outputWeights, outputVelocity, gradOutput, learningRate, scale);
        update(outputBiases, outputBiasVelocity, gradOutputBias, learningRate, scale);

        return totalLoss * scale;
    }

    @Override
    public synchronized NeuralNetworkState snapshot() {
        return new NeuralNetworkState(
                inputSize,
                hiddenSize,
                OUTPUT_SIZE,
                inputWeights,
                hiddenBiases,
                outputWeights,
                outputBiases,
                personalMemory.snapshot()
        );
    }

    @Override
    public synchronized void restore(NeuralNetworkState state) {
        if (state.inputSize() != inputSize || state.hiddenSize() != hiddenSize || state.outputSize() != OUTPUT_SIZE) {
            throw new IllegalArgumentException("Архитектура модели не совпадает с архитектурой приложения");
        }

        System.arraycopy(state.inputWeights(), 0, inputWeights, 0, inputWeights.length);
        System.arraycopy(state.hiddenBiases(), 0, hiddenBiases, 0, hiddenBiases.length);
        System.arraycopy(state.outputWeights(), 0, outputWeights, 0, outputWeights.length);
        System.arraycopy(state.outputBiases(), 0, outputBiases, 0, outputBiases.length);
        Arrays.fill(inputVelocity, 0.0);
        Arrays.fill(hiddenBiasVelocity, 0.0);
        Arrays.fill(outputVelocity, 0.0);
        Arrays.fill(outputBiasVelocity, 0.0);
        personalMemory.restore(state.personalExamples());
    }

    @Override
    public synchronized void learnExample(DigitSample sample) {
        if (inputSize != DigitSample.PIXEL_COUNT) {
            throw new IllegalArgumentException("Личные примеры требуют входа 28×28");
        }

        personalMemory.add(sample);
    }

    private ForwardPass forward(double[] pixels) {
        if (pixels == null || pixels.length != inputSize) {
            throw new IllegalArgumentException("Ожидался вектор из " + inputSize + " элементов");
        }

        for (double pixel : pixels) {
            if (!Double.isFinite(pixel) || pixel < 0.0 || pixel > 1.0) {
                throw new IllegalArgumentException("Яркость пикселя должна находиться в диапазоне [0; 1]");
            }
        }

        double[] hiddenPre = new double[hiddenSize];
        double[] hidden = new double[hiddenSize];

        for (int neuron = 0; neuron < hiddenSize; neuron++) {
            double sum = hiddenBiases[neuron];
            int offset = neuron * inputSize;

            for (int input = 0; input < inputSize; input++) {
                sum += inputWeights[offset + input] * pixels[input];
            }
            hiddenPre[neuron] = sum;
            hidden[neuron] = Math.max(0.0, sum);
        }

        double[] logits = new double[OUTPUT_SIZE];

        for (int output = 0; output < OUTPUT_SIZE; output++) {
            double sum = outputBiases[output];
            int offset = output * hiddenSize;

            for (int hiddenIndex = 0; hiddenIndex < hiddenSize; hiddenIndex++) {
                sum += outputWeights[offset + hiddenIndex] * hidden[hiddenIndex];
            }
            logits[output] = sum;
        }

        return new ForwardPass(hiddenPre, hidden, softmax(logits));
    }

    private double[] softmax(double[] logits) {
        double maximum = Arrays.stream(logits).max().orElse(0.0);
        double total = 0.0;
        double[] result = new double[logits.length];

        for (int index = 0; index < logits.length; index++) {
            result[index] = Math.exp(logits[index] - maximum);
            total += result[index];
        }

        for (int index = 0; index < result.length; index++) {
            result[index] /= total;
        }

        return result;
    }

    private void initialize(long seed) {
        Random random = new Random(seed);
        double inputScale = Math.sqrt(2.0 / inputSize);
        double outputScale = Math.sqrt(2.0 / hiddenSize);

        for (int index = 0; index < inputWeights.length; index++) {
            inputWeights[index] = random.nextGaussian() * inputScale;
        }

        for (int index = 0; index < outputWeights.length; index++) {
            outputWeights[index] = random.nextGaussian() * outputScale;
        }
    }

    private void update(double[] values, double[] velocities, double[] gradients, double learningRate, double scale) {
        for (int index = 0; index < values.length; index++) {
            velocities[index] = MOMENTUM * velocities[index] - learningRate * gradients[index] * scale;
            values[index] += velocities[index];
        }
    }

    private record ForwardPass(double[] hiddenPreActivation, double[] hidden, double[] probabilities) {
    }
}
