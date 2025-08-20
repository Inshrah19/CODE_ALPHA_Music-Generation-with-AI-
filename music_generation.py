import os
import numpy as np
from music21 import converter, instrument, note, chord, stream
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical
import pygame
import time

# Step 1: Load MIDI files from a folder and extract note/chord sequences
def get_notes_from_midi(midi_folder):
    notes = []
    for file in os.listdir(midi_folder):
        if file.endswith(".mid") or file.endswith(".midi"):
            file_path = os.path.join(midi_folder, file)
            midi = converter.parse(file_path)
            parts = instrument.partitionByInstrument(midi)

            if parts:  # Instrument parts exist
                notes_to_parse = parts.parts[0].recurse()
            else:  # Flat notes
                notes_to_parse = midi.flat.notes

            for element in notes_to_parse:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    notes.append('.'.join(str(n) for n in element.normalOrder))
    return notes

# Step 2: Prepare sequences for LSTM training
def prepare_sequences(notes, sequence_length=100):
    pitchnames = sorted(set(notes))
    note_to_int = {note: number for number, note in enumerate(pitchnames)}

    network_input = []
    network_output = []

    for i in range(len(notes) - sequence_length):
        seq_in = notes[i:i + sequence_length]
        seq_out = notes[i + sequence_length]
        network_input.append([note_to_int[note] for note in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)

    X = np.reshape(network_input, (n_patterns, sequence_length, 1))
    X = X / float(len(pitchnames))
    y = to_categorical(network_output)

    return X, y, network_input, pitchnames, note_to_int

# Step 3: Build LSTM model
def build_model(input_shape, n_vocab):
    model = Sequential()
    model.add(LSTM(512, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(512, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(512))
    model.add(Dense(256))
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    return model

# Step 4: Generate music using trained model
def generate_notes(model, network_input, pitchnames, note_to_int, int_to_note, generate_length=500):
    start = np.random.randint(0, len(network_input) - 1)
    pattern = network_input[start].copy()
    prediction_output = []

    for _ in range(generate_length):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(len(pitchnames))
        prediction = model.predict(prediction_input, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)
        pattern.append(index)
        pattern = pattern[1:]
    return prediction_output

# Step 5: Convert notes to MIDI and save
def create_midi(prediction_output, output_file='generated_music.mid'):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if ('.' in pattern) or pattern.isdigit():  # chord
            notes_in_chord = pattern.split('.')
            notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                notes.append(new_note)
            new_chord = chord.Chord(notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:  # single note
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=output_file)
    print(f"MIDI file saved as {output_file}")

# Step 6: Play MIDI file using pygame
def play_midi(file_path):
    pygame.init()
    pygame.mixer.init()
    try:
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()
        print(f"Playing {file_path}...")
        while pygame.mixer.music.get_busy():
            time.sleep(1)
        pygame.mixer.music.stop()
    except Exception as e:
        print(f"Error playing MIDI: {e}")
    finally:
        pygame.mixer.quit()
        pygame.quit()

# Main execution sequence
if __name__ == "__main__":
    midi_folder = r"C:\Users\Latitude\Desktop\music_generation\midi_songs"
    notes = get_notes_from_midi(midi_folder)
    print(f"Extracted {len(notes)} notes/chords.")

    X, y, network_input, pitchnames, note_to_int = prepare_sequences(notes)

    model = build_model((X.shape[1], X.shape[2]), len(pitchnames))
    print(model.summary())

    model.fit(X, y, epochs=50, batch_size=64)

    model.save('music_generation_model.h5')

    int_to_note = {number: note for note, number in note_to_int.items()}
    generated_notes = generate_notes(model, network_input, pitchnames, note_to_int, int_to_note)

    midi_output_file = 'generated_music.mid'
    create_midi(generated_notes, output_file=midi_output_file)

    # Play the generated MIDI file
    play_midi(midi_output_file)
