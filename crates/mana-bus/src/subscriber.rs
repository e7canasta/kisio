//! Typed subscriber wrapper.

use crate::error::ManaBusError;
use core::fmt::Debug;
use core::ops::Deref;
use iceoryx2::port::subscriber::Subscriber as IoxSubscriber;
use iceoryx2::prelude::ipc;
use iceoryx2::sample::Sample as IoxSample;

/// A typed subscriber port.
pub struct Subscriber<T: Default + Debug + Copy + 'static> {
    inner: IoxSubscriber<ipc::Service, T, ()>,
}

impl<T: Default + Debug + Copy + 'static> Subscriber<T> {
    pub(crate) fn new(inner: IoxSubscriber<ipc::Service, T, ()>) -> Self {
        Self { inner }
    }

    /// Try to take the next available sample.  Returns `Ok(None)` when
    /// the queue is empty.
    pub fn try_receive(&self) -> Result<Option<Sample<T>>, ManaBusError> {
        match self
            .inner
            .receive()
            .map_err(|e| ManaBusError::Receive(e.to_string()))?
        {
            Some(s) => Ok(Some(Sample { inner: s })),
            None => Ok(None),
        }
    }
}

/// A received sample — borrowed view into the SHM slot owned by iceoryx2.
///
/// `Deref`s to `T`, so call sites can `&*sample` to get a `&T`.
pub struct Sample<T: Default + Debug + Copy + 'static> {
    inner: IoxSample<ipc::Service, T, ()>,
}

impl<T: Default + Debug + Copy + 'static> Deref for Sample<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.inner.payload()
    }
}
