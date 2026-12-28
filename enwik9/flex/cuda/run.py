"""Run in .experiments/flex/cuda alongside bench.sh."""
import signal
import subprocess as sp


def timeout(*_):
    raise TimeoutError('No response from the benchmark. Check bench.log.')


def run(mode):
    signal.alarm(600)
    with open('commands', 'w') as stream:
        print(mode, file=stream)
    if mode >= 0:
        with open('done') as response:
            ident, duration = response.read().split()
        if int(ident) != mode:
            raise RuntimeError('Unexpected mode')
        print(mode, duration, round(32768 / float(duration)), flush=True)
    signal.alarm(0)


if __name__ == '__main__':
    signal.signal(signal.SIGALRM, timeout)
    with sp.Popen(['./service'], stdin=sp.PIPE, stdout=sp.PIPE, text=True) as server:
        try:
            if server.stdout.readline().strip() != 'ready':
                raise RuntimeError('CUDA service startup failed')
            for mode in [18, 78, 158, 318, 638, 1278, 178, 818, 1278, 638, 318, 158, 78, 18, 178, 818, -1]:
                run(mode)
        finally:
            server.communicate('\n')
