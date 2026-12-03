package ru.coursework.digits.infrastructure.model;

import ru.coursework.digits.domain.model.NeuralNetworkState;
import ru.coursework.digits.domain.model.DigitSample;
import java.util.ArrayList;
import ru.coursework.digits.domain.port.ModelStorePort;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

public final class BinaryModelStore implements ModelStorePort {
    private static final int MAGIC = 0x444E4554;
    private static final int VERSION = 2;

    @Override
    public void save(Path path, NeuralNetworkState state) throws IOException {
        Path absolute = path.toAbsolutePath().normalize();
        Files.createDirectories(absolute.getParent());
        Path temporary = Files.createTempFile(absolute.getParent(), "digit-model-", ".tmp");

        try {
            try (DataOutputStream output = new DataOutputStream(
                    new BufferedOutputStream(Files.newOutputStream(temporary)))) {
                write(output, state);
            }

            try {
                Files.move(temporary, absolute, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException exception) {
                Files.move(temporary, absolute, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(temporary);
        }
    }

    @Override
    public NeuralNetworkState load(Path path) throws IOException {
        try (InputStream input = Files.newInputStream(path)) {
            return read(input);
        }
    }

    public NeuralNetworkState read(InputStream stream) throws IOException {
        try (DataInputStream input = new DataInputStream(new BufferedInputStream(stream))) {
            if (input.readInt() != MAGIC) {
                throw new IOException("Выбранный файл не является моделью Digit Recognizer");
            }

            int version = input.readInt();

            if (version < 1 || version > VERSION) {
                throw new IOException("Версия модели не поддерживается");
            }

            int inputSize = input.readInt();
            int hiddenSize = input.readInt();
            int outputSize = input.readInt();
            NeuralNetworkState.validateArchitecture(inputSize, hiddenSize, outputSize);

            double[] inputWeights = readArray(input, inputSize * hiddenSize);
            double[] hiddenBiases = readArray(input, hiddenSize);
            double[] outputWeights = readArray(input, hiddenSize * outputSize);
            double[] outputBiases = readArray(input, outputSize);
            var examples = new ArrayList<DigitSample>();

            if (version >= 2) {
                int count = input.readInt();

                if (count < 0 || count > 200) {
                    throw new IOException("Некорректное число личных примеров");
                }

                for (int i = 0; i < count; i++) {
                    examples.add(new DigitSample(readArray(input, DigitSample.PIXEL_COUNT), input.readInt()));
                }
            }

            return new NeuralNetworkState(
                    inputSize,
                    hiddenSize,
                    outputSize,
                    inputWeights,
                    hiddenBiases,
                    outputWeights,
                    outputBiases,
                    examples
            );
        } catch (IllegalArgumentException exception) {
            throw new IOException("Некорректная модель: " + exception.getMessage(), exception);
        }
    }

    private void write(DataOutputStream output, NeuralNetworkState state) throws IOException {
        output.writeInt(MAGIC);
        output.writeInt(VERSION);
        output.writeInt(state.inputSize());
        output.writeInt(state.hiddenSize());
        output.writeInt(state.outputSize());
        writeArray(output, state.inputWeights());
        writeArray(output, state.hiddenBiases());
        writeArray(output, state.outputWeights());
        writeArray(output, state.outputBiases());
        output.writeInt(state.personalExamples().size());

        for (DigitSample sample : state.personalExamples()) {
            writeArray(output, sample.pixels());
            output.writeInt(sample.label());
        }
    }

    private void writeArray(DataOutputStream output, double[] values) throws IOException {
        for (double value : values) {
            output.writeDouble(value);
        }
    }

    private double[] readArray(DataInputStream input, int length) throws IOException {
        if (length < 0 || length > 10_000_000) {
            throw new IOException("Некорректный размер массива модели");
        }
        double[] values = new double[length];

        for (int index = 0; index < length; index++) {
            values[index] = input.readDouble();
        }

        return values;
    }
}
