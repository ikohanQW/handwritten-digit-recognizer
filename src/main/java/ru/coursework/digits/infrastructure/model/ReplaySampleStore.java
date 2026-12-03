package ru.coursework.digits.infrastructure.model;

import ru.coursework.digits.domain.model.DigitSample;

import java.io.DataInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.GZIPInputStream;

public final class ReplaySampleStore {
    public List<DigitSample> loadBundled() {
        var stream = getClass().getResourceAsStream("/model/replay.bin.gz");

        if (stream == null) {
            throw new IllegalStateException("Не найдены опорные примеры для дообучения");
        }

        try (var input = new DataInputStream(new GZIPInputStream(stream))) {
            int count = input.readInt();

            if (count != 600) {
                throw new IOException("Некорректное число опорных примеров");
            }

            List<DigitSample> samples = new ArrayList<>(count);

            for (int index = 0; index < count; index++) {
                int label = input.readUnsignedByte();
                double[] pixels = new double[DigitSample.PIXEL_COUNT];

                for (int pixel = 0; pixel < pixels.length; pixel++) {
                    pixels[pixel] = input.readFloat();
                }

                samples.add(new DigitSample(pixels, label));
            }

            return List.copyOf(samples);
        } catch (IOException exception) {
            throw new IllegalStateException("Не удалось прочитать опорные примеры", exception);
        }
    }
}
