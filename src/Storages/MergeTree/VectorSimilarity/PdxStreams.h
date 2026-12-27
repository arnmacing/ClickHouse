#pragma once

#include <Common/VectorWithMemoryTracking.h>
#include <IO/ReadBuffer.h>
#include <IO/WriteBuffer.h>

#include <streambuf>

namespace DB
{

/// `std::streambuf` over a `WriteBuffer`, for cwida/PDX `IPDXIndex::SaveToStream(std::ostream &)`.
/// Unbuffered: there is no put area, every byte goes straight to the `WriteBuffer`, which buffers itself.
class WriteBufferStreamBuf : public std::streambuf
{
public:
    explicit WriteBufferStreamBuf(WriteBuffer & out_);

protected:
    std::streamsize xsputn(const char * s, std::streamsize n) override;
    int_type overflow(int_type ch) override;

private:
    WriteBuffer & out;
};

/// `std::streambuf` over a `ReadBuffer`, for `PDX::LoadPDXIndexFromStream(std::istream &)`.
///
/// Zero-copy: the get area is a window over the working buffer of the `ReadBuffer`. The stream never reads ahead of
/// what the `std::istream` consumed: `underflow` first commits the consumed bytes to the `ReadBuffer` and only then
/// calls `ReadBuffer::next`. Granules of a vector similarity index follow each other in one compressed stream, so
/// after the last read `commit` must move `ReadBuffer::position` to the first byte the stream did not consume; the
/// destructor commits as well. The `ReadBuffer` must not be used directly while a `ReadBufferStreamBuf` over it is
/// alive, otherwise the window is stale.
///
/// `prefix` holds bytes that were already taken from the `ReadBuffer`; the stream returns them first.
///
/// A `DB::Exception` thrown by `ReadBuffer::next` propagates through `std::istream` operations only when `badbit` is
/// in the exception mask of the stream (`stream.exceptions(std::ios::badbit)`); otherwise the standard library
/// swallows it and sets `badbit`.
class ReadBufferStreamBuf : public std::streambuf
{
public:
    explicit ReadBufferStreamBuf(ReadBuffer & in_, VectorWithMemoryTracking<char> prefix_ = {});
    ~ReadBufferStreamBuf() override;

    ReadBufferStreamBuf(const ReadBufferStreamBuf &) = delete;
    ReadBufferStreamBuf & operator=(const ReadBufferStreamBuf &) = delete;

    /// Moves `ReadBuffer::position` to the first byte not consumed by the stream.
    void commit();

protected:
    int_type underflow() override;
    std::streamsize xsgetn(char * s, std::streamsize n) override;

private:
    /// Points the get area at the unread part of the working buffer of `in`.
    void attachWindow();

    ReadBuffer & in;
    VectorWithMemoryTracking<char> prefix;
    bool reading_prefix;
};

}
