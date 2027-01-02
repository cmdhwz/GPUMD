"""Generate a test-only SHC replay source to control WPE run-to-run nondeterminism.

Usage: make_shc_replay.py src/measure/interface_shc.cu <new-output.cu>
When compiling from src, add -Imeasure and substitute the generated .cu for
measure/interface_shc.cu as the compiler input. Link a separate WPE test binary;
do not overwrite the production executable or source.
"""
import argparse
from pathlib import Path


MARKER = '    gpu_store_interface_shc_sample<<<blocks, threads>>>('
VELOCITY_ARG = '''      gpu_coefficients_.data(),
      atom.velocity_per_atom.data(),
      1000.0 / TIME_UNIT_CONVERSION,'''
INSTRUMENT = r'''    const double* shc_sample_velocity = atom.velocity_per_atom.data();
    GPU_Vector<double> shc_replay_velocity;
    if (charge_nep_) {
      struct ReplayFile {
        FILE* file;
        bool reading;
        ReplayFile() : file(nullptr), reading(std::getenv("SHC_REPLAY_FILE") != nullptr) {
          const char* path = reading ? std::getenv("SHC_REPLAY_FILE") : "replay.bin";
          file = std::fopen(path, reading ? "rb" : "wb");
          if (!file) PRINT_INPUT_ERROR("SHC replay: failed to open file.\n");
        }
        ~ReplayFile() {
          if (std::fclose(file) != 0) {
            std::fprintf(stderr, "SHC replay: failed to close file.\n");
            std::exit(EXIT_FAILURE);
          }
        }
      };
      static ReplayFile replay;
      const size_t coefficient_count = checked_product(size_t(selected_count), 3);
      const size_t velocity_count = checked_product(size_t(atom.number_of_atoms), 3);
      std::vector<double> coefficients(coefficient_count), velocity(velocity_count);
      if (replay.reading) {
        if (std::fread(coefficients.data(), sizeof(double), coefficient_count, replay.file) != coefficient_count ||
            std::fread(velocity.data(), sizeof(double), velocity_count, replay.file) != velocity_count)
          PRINT_INPUT_ERROR("SHC replay: incomplete or unreadable frame.\n");
        gpu_coefficients_.copy_from_host(coefficients.data(), coefficient_count);
        shc_replay_velocity.resize(velocity_count);
        shc_replay_velocity.copy_from_host(velocity.data(), velocity_count);
        shc_sample_velocity = shc_replay_velocity.data();
      } else {
        gpu_coefficients_.copy_to_host(coefficients.data(), coefficient_count);
        atom.velocity_per_atom.copy_to_host(velocity.data(), velocity_count);
        if (std::fwrite(coefficients.data(), sizeof(double), coefficient_count, replay.file) != coefficient_count ||
            std::fwrite(velocity.data(), sizeof(double), velocity_count, replay.file) != velocity_count ||
            std::fflush(replay.file) != 0)
          PRINT_INPUT_ERROR("SHC replay: failed to write frame.\n");
      }
    }
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.input.read_text(encoding='utf-8')
    if source.count(MARKER) != 1 or source.count(VELOCITY_ARG) != 1:
        parser.error('input does not have the expected unique SHC sampling call')
    source = source.replace(MARKER, INSTRUMENT + MARKER, 1)
    source = source.replace(VELOCITY_ARG, VELOCITY_ARG.replace(
        'atom.velocity_per_atom.data()', 'shc_sample_velocity'), 1)
    with args.output.open('x', encoding='utf-8', newline='\n') as output:
        output.write(source)


if __name__ == '__main__':
    main()
