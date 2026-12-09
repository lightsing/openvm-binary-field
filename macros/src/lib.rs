use openvm_binary_field_model::{Field, DESCRIPTOR_BYTES, MAX_FIELDS};
use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use syn::{
    braced, bracketed,
    parse::{Parse, ParseStream},
    parse_macro_input,
    punctuated::Punctuated,
    Error, Ident, LitInt, LitStr, Result, Token, Type, Visibility,
};

mod kw {
    syn::custom_keyword!(degree);
    syn::custom_keyword!(tail);
    syn::custom_keyword!(base);
    syn::custom_keyword!(coefficients);
}

struct Declaration {
    visibility: Visibility,
    name: Ident,
    field: Field,
    base: Option<Type>,
}

fn header(input: ParseStream<'_>) -> Result<(Visibility, Ident)> {
    let visibility = input.parse()?;
    input.parse::<Token![struct]>()?;
    Ok((visibility, input.parse()?))
}

struct Polynomial(Declaration);

impl Parse for Polynomial {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let (visibility, name) = header(input)?;
        let members;
        braced!(members in input);
        members.parse::<kw::degree>()?;
        members.parse::<Token![:]>()?;
        let degree = members.parse::<LitInt>()?.base10_parse()?;
        members.parse::<Token![,]>()?;
        members.parse::<kw::tail>()?;
        members.parse::<Token![:]>()?;
        let tail = members.parse::<LitInt>()?.base10_parse()?;
        let _ = members.parse::<Option<Token![,]>>()?;
        if !members.is_empty() {
            return Err(members.error("unexpected polynomial field parameter"));
        }
        Ok(Self(Declaration {
            visibility,
            name,
            field: Field::Polynomial { degree, tail },
            base: None,
        }))
    }
}

struct Quadratic(Declaration);

impl Parse for Quadratic {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let (visibility, name) = header(input)?;
        let members;
        braced!(members in input);
        members.parse::<kw::base>()?;
        members.parse::<Token![:]>()?;
        let base: Type = members.parse()?;
        members.parse::<Token![,]>()?;
        members.parse::<kw::tail>()?;
        members.parse::<Token![:]>()?;
        let base_tail = members.parse::<LitInt>()?.base10_parse()?;
        members.parse::<Token![,]>()?;
        members.parse::<kw::coefficients>()?;
        members.parse::<Token![:]>()?;
        let entries;
        bracketed!(entries in members);
        let entries = Punctuated::<LitInt, Token![,]>::parse_terminated(&entries)?;
        let coefficients = entries
            .iter()
            .map(LitInt::base10_parse)
            .collect::<Result<Vec<u64>>>()?
            .try_into()
            .map_err(|_| Error::new_spanned(&name, "expected three quadratic coefficients"))?;
        let _ = members.parse::<Option<Token![,]>>()?;
        if !members.is_empty() {
            return Err(members.error("unexpected quadratic field parameter"));
        }
        Ok(Self(Declaration {
            visibility,
            name,
            field: Field::quadratic(base_tail, coefficients),
            base: Some(base),
        }))
    }
}

struct Symbols {
    setup: LitStr,
    mul: LitStr,
    mixed: LitStr,
}

impl Symbols {
    fn new(descriptor: &[u8; DESCRIPTOR_BYTES]) -> Self {
        use std::fmt::Write;

        let mut id = String::with_capacity(2 * DESCRIPTOR_BYTES);
        for byte in descriptor {
            write!(id, "{byte:02x}").unwrap();
        }
        Self {
            setup: LitStr::new(
                &format!("__openvm_binary_field_setup_{id}"),
                Span::call_site(),
            ),
            mul: LitStr::new(
                &format!("__openvm_binary_field_mul_{id}"),
                Span::call_site(),
            ),
            mixed: LitStr::new(
                &format!("__openvm_binary_field_mixed_{id}"),
                Span::call_site(),
            ),
        }
    }
}

fn declare(declaration: Declaration) -> Result<proc_macro2::TokenStream> {
    let Declaration {
        visibility,
        name,
        field,
        base,
    } = declaration;
    field
        .validate()
        .map_err(|message| Error::new_spanned(&name, message))?;
    let bytes = field.bytes();
    let Symbols { setup, mul, mixed } = Symbols::new(&field.descriptor());
    let model = quote!(::openvm_binary_field_guest::Field);
    let (definition, extra, declaration_check) = match field {
        Field::Polynomial { degree, tail } => {
            let base_implementation = (degree == 64).then(|| {
                let tail = tail as u64;
                quote! {
                    // SAFETY: the value stores exactly eight bytes with 4-byte alignment.
                    unsafe impl ::openvm_binary_field_guest::BinaryField64 for #name {
                        const TAIL: u64 = #tail;
                        fn aligned_le_bytes(&self) -> &[u8; 8] { &self.0 }
                    }
                }
            });
            (
                quote!(#model::Polynomial { degree: #degree, tail: #tail }),
                None,
                base_implementation,
            )
        }
        Field::Quadratic {
            base_tail,
            coefficients: [b, a, monic],
        } => {
            let base = base.expect("quadratic declaration has a base type");
            (
                quote!(#model::quadratic(#base_tail, [#b, #a, #monic])),
                Some(quote! {
                    #[inline]
                    pub fn mul_base(&self, rhs: &#base) -> Self {
                        let mut output = Self::ZERO;
                        output.mul_base_to(self, rhs);
                        output
                    }

                    #[inline]
                    pub fn mul_base_assign(&mut self, rhs: &#base) {
                        let lhs = core::ptr::from_mut(self).cast::<u8>();
                        // SAFETY: the output can alias its left input. The right input is read only.
                        unsafe { Self::__mul_base(lhs, lhs, ::openvm_binary_field_guest::BinaryField64::aligned_le_bytes(rhs).as_ptr()) };
                    }

                    #[inline]
                    pub fn mul_base_to(&mut self, lhs: &Self, rhs: &#base) {
                        // SAFETY: all pointers are live, aligned, and have the declared widths.
                        unsafe {
                            Self::__mul_base(
                                core::ptr::from_mut(self).cast(),
                                core::ptr::from_ref(lhs).cast(),
                                ::openvm_binary_field_guest::BinaryField64::aligned_le_bytes(rhs).as_ptr(),
                            )
                        };
                    }

                    #[inline]
                    unsafe fn __mul_base(output: *mut u8, lhs: *const u8, rhs: *const u8) {
                        #[cfg(target_os = "zkvm")]
                        {
                            Self::set_up_once();
                            unsafe extern "C" {
                                #[link_name = #mixed]
                                fn mixed(output: *mut u8, lhs: *const u8, rhs: *const u8);
                            }
                            // SAFETY: the caller provides valid operands of the required sizes.
                            unsafe { mixed(output, lhs, rhs) };
                        }
                        #[cfg(not(target_os = "zkvm"))]
                        {
                            // SAFETY: the caller provides valid operands of the required sizes.
                            let lhs = unsafe { lhs.cast::<[u8; 16]>().read() };
                            let rhs = unsafe { rhs.cast::<[u8; 8]>().read() };
                            let result = Self::FIELD.multiply_base(
                                u128::from_le_bytes(lhs), u64::from_le_bytes(rhs),
                            );
                            unsafe { output.cast::<[u8; 16]>().write(result.to_le_bytes()) };
                        }
                    }
                }),
                Some(quote! {
                    const _: () = assert!(
                        <#base as ::openvm_binary_field_guest::BinaryField64>::TAIL == #base_tail,
                        "quadratic base type and base polynomial differ",
                    );
                }),
            )
        }
    };

    Ok(quote! {
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        #[repr(C, align(4))]
        #visibility struct #name([u8; #bytes]);

        impl #name {
            pub const FIELD: ::openvm_binary_field_guest::Field = #definition;
            pub const ZERO: Self = Self([0; #bytes]);
            pub const ONE: Self = Self::from_bits(1);

            pub const fn from_le_bytes(bytes: [u8; #bytes]) -> Self {
                Self(bytes)
            }

            pub const fn as_le_bytes(&self) -> &[u8; #bytes] {
                &self.0
            }

            pub const fn from_bits(bits: u128) -> Self {
                assert!(#bytes == 16 || bits <= u64::MAX as u128, "bits exceed the field width");
                let bytes = bits.to_le_bytes();
                let mut result = [0; #bytes];
                let mut i = 0;
                while i < #bytes {
                    result[i] = bytes[i];
                    i += 1;
                }
                Self(result)
            }

            pub fn to_bits(self) -> u128 {
                let mut bytes = [0; 16];
                bytes[..#bytes].copy_from_slice(&self.0);
                u128::from_le_bytes(bytes)
            }

            #[inline]
            pub fn set_up_once() {
                #[cfg(target_os = "zkvm")]
                {
                    use core::sync::atomic::{AtomicBool, Ordering};
                    static SET_UP: AtomicBool = AtomicBool::new(false);
                    #[repr(C, align(4))]
                    struct Aligned([u8; ::openvm_binary_field_guest::DESCRIPTOR_BYTES]);
                    static DESCRIPTOR: Aligned = Aligned(#name::FIELD.descriptor());
                    if !SET_UP.load(Ordering::Relaxed) {
                        unsafe extern "C" {
                            #[link_name = #setup]
                            fn setup(descriptor: *const u8);
                        }
                        // SAFETY: the descriptor is static, 4-byte aligned, and 32 bytes long.
                        unsafe { setup(DESCRIPTOR.0.as_ptr()) };
                        SET_UP.store(true, Ordering::Relaxed);
                    }
                }
            }

            #[inline]
            pub fn mul(&self, rhs: &Self) -> Self {
                let mut output = Self::ZERO;
                // SAFETY: all pointers are live, aligned, and have the declared width.
                unsafe {
                    Self::__mul(
                        core::ptr::from_mut(&mut output).cast(),
                        core::ptr::from_ref(self).cast(),
                        core::ptr::from_ref(rhs).cast(),
                    )
                };
                output
            }

            #[inline]
            pub fn mul_assign(&mut self, rhs: &Self) {
                let lhs = core::ptr::from_mut(self).cast::<u8>();
                // SAFETY: the output can alias its left input.
                unsafe { Self::__mul(lhs, lhs, core::ptr::from_ref(rhs).cast()) };
            }

            #[inline]
            pub fn square(&self) -> Self {
                self.mul(self)
            }

            #[inline]
            pub fn square_assign(&mut self) {
                let value = core::ptr::from_mut(self).cast::<u8>();
                // SAFETY: the native operation captures both inputs before writing.
                unsafe { Self::__mul(value, value, value) };
            }

            #[inline]
            unsafe fn __mul(output: *mut u8, lhs: *const u8, rhs: *const u8) {
                #[cfg(target_os = "zkvm")]
                {
                    Self::set_up_once();
                    unsafe extern "C" {
                        #[link_name = #mul]
                        fn mul(output: *mut u8, lhs: *const u8, rhs: *const u8);
                    }
                    // SAFETY: the caller provides valid operands of the required width.
                    unsafe { mul(output, lhs, rhs) };
                }
                #[cfg(not(target_os = "zkvm"))]
                {
                    // SAFETY: the caller provides valid operands of the required width.
                    let lhs = unsafe { lhs.cast::<Self>().read() };
                    let rhs = unsafe { rhs.cast::<Self>().read() };
                    let result = Self::from_bits(Self::FIELD.multiply(lhs.to_bits(), rhs.to_bits()));
                    unsafe { output.cast::<Self>().write(result) };
                }
            }

            #extra
        }

        #declaration_check

        impl core::ops::Add for #name {
            type Output = Self;

            fn add(self, rhs: Self) -> Self {
                Self(core::array::from_fn(|i| self.0[i] ^ rhs.0[i]))
            }
        }
    })
}

/// Declares an aligned polynomial-basis binary field with a literal degree and tail.
#[proc_macro]
pub fn binary_field_declare(input: TokenStream) -> TokenStream {
    let Polynomial(declaration) = parse_macro_input!(input as Polynomial);
    declare(declaration)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

/// Declares a quadratic tower over a previously declared 64-bit binary field.
#[proc_macro]
pub fn binary_extension_declare(input: TokenStream) -> TokenStream {
    let Quadratic(declaration) = parse_macro_input!(input as Quadratic);
    declare(declaration)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

fn parse_descriptor(literal: &LitStr) -> Result<[u8; DESCRIPTOR_BYTES]> {
    let value = literal.value();
    let error = || Error::new_spanned(literal, "expected 32 canonical descriptor bytes in hex");
    if !value.is_ascii() || value.len() != 2 * DESCRIPTOR_BYTES {
        return Err(error());
    }
    let mut bytes = [0; DESCRIPTOR_BYTES];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[i * 2..i * 2 + 2], 16).map_err(|_| error())?;
    }
    let tail = u128::from_le_bytes(bytes[8..24].try_into().unwrap());
    let field = match bytes[0] {
        1 => Field::Polynomial { degree: 64, tail },
        2 => Field::poly128(tail),
        3 => {
            let read = |start| u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap());
            Field::quadratic(read(8), [read(16), read(24), 1])
        }
        _ => return Err(error()),
    };
    if field.descriptor() != bytes {
        return Err(error());
    }
    field
        .validate()
        .map_err(|message| Error::new_spanned(literal, message))?;
    Ok(bytes)
}

/// Emits the ABI entry points in the configuration's field-index order.
#[proc_macro]
pub fn binary_field_init(input: TokenStream) -> TokenStream {
    let fields = parse_macro_input!(input with Punctuated::<LitStr, Token![,]>::parse_terminated);
    let generate = || -> Result<_> {
        if fields.len() > MAX_FIELDS {
            return Err(Error::new(Span::call_site(), "too many binary fields"));
        }
        let mut seen = Vec::new();
        let mut bindings = Vec::new();
        for (index, literal) in fields.iter().enumerate() {
            let descriptor = parse_descriptor(literal)?;
            if seen.contains(&descriptor) {
                return Err(Error::new_spanned(literal, "duplicate binary field"));
            }
            seen.push(descriptor);
            let Symbols { setup, mul, mixed } = Symbols::new(&descriptor);
            let mixed_binding = (descriptor[0] == 3).then(|| quote! {
                #[unsafe(export_name = #mixed)]
                unsafe extern "C" fn multiply_base(output: *mut u8, lhs: *const u8, rhs: *const u8) {
                    unsafe { ::openvm_binary_field_guest::__multiply::<#index, true>(output, lhs, rhs) };
                }
            });
            bindings.push(quote! {
                #[cfg(target_os = "zkvm")]
                const _: () = {
                    #[unsafe(export_name = #setup)]
                    unsafe extern "C" fn setup(descriptor: *const u8) {
                        unsafe { ::openvm_binary_field_guest::__setup::<#index>(descriptor) };
                    }

                    #[unsafe(export_name = #mul)]
                    unsafe extern "C" fn multiply(output: *mut u8, lhs: *const u8, rhs: *const u8) {
                        unsafe { ::openvm_binary_field_guest::__multiply::<#index, false>(output, lhs, rhs) };
                    }

                    #mixed_binding
                };
            });
        }
        Ok(quote!(#(#bindings)*))
    };
    generate().unwrap_or_else(Error::into_compile_error).into()
}
